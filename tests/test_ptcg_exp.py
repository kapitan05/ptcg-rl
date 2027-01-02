"""Tests for the experiment layer: configs, seeds, subsets, statistics, Slurm, health checks."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ptcg_exp import baseline, compare, config, health, power, seeds, slurm, subsets  # noqa: E402
from ptcg_exp.evaluate import build_roster, pair_table, promote, wilson  # noqa: E402

# ---------------------------------------------------------------------------- config


def test_all_repo_configs_validate() -> None:
    """Every committed config must load (catches typos: unknown keys are rejected)."""
    paths = sorted((ROOT / "configs").rglob("*.yaml"))
    assert paths
    for p in paths:
        if p.parent.name == "base" and p.name == "full.yaml":
            continue  # partial base, only meaningful when extended
        if p.name == "b0.yaml":
            baseline.load(p)  # B0 file manifest, not an experiment
            continue
        config.load(p)


def test_extends_merges_and_hash_is_stable(tmp_path: Path) -> None:
    """Child overrides win, nested dicts merge, and key order doesn't change the hash."""
    (tmp_path / "base.yaml").write_text("resources: {cpus: 4, mem: 8G}\nseeds: [0]\n")
    (tmp_path / "a.yaml").write_text(
        "extends: base.yaml\nname: x\nowner: A\nquestion: q\nresources: {cpus: 16}\n"
    )
    (tmp_path / "b.yaml").write_text(
        "question: q\nowner: A\nname: x\nextends: base.yaml\nresources: {cpus: 16}\n"
    )
    a, b = config.load(tmp_path / "a.yaml"), config.load(tmp_path / "b.yaml")
    assert a.resources.cpus == 16 and a.resources.mem == "8G"
    assert a.config_hash() == b.config_hash()
    c = a.model_copy(update=dict(seeds=[1]))
    assert c.config_hash() != a.config_hash()


def test_unknown_key_rejected(tmp_path: Path) -> None:
    """A misspelled option must fail loudly instead of silently using a default."""
    (tmp_path / "bad.yaml").write_text(
        "name: x\nowner: A\nquestion: q\nstages: {gbdt: {thread: 4}}\n"
    )
    with pytest.raises(Exception):
        config.load(tmp_path / "bad.yaml")


# ---------------------------------------------------------------------------- seeds


def test_seed_derivation_stable_distinct_and_disjoint() -> None:
    """Derived seeds are reproducible, differ per name, and never meet the eval range."""
    assert seeds.derive(0, "gbdt", "split") == seeds.derive(0, "gbdt", "split")
    tree = seeds.seed_tree(0, {"gbdt": ["split", "train"], "ppo": ["arena", "sample"]})
    flat = [v for s in tree.values() for v in s.values()]
    assert len(set(flat)) == len(flat)
    assert all(seeds.TRAIN_RANGE[0] <= v < seeds.TRAIN_RANGE[1] for v in flat)
    e = seeds.eval_seed("rating_v1")
    assert seeds.EVAL_RANGE[0] <= e < seeds.EVAL_RANGE[1]
    assert e + 100 * 1_000_000 < 2**32
    seeds.assert_disjoint(flat, [e], span=10_000)
    with pytest.raises(ValueError):
        seeds.assert_disjoint([e - 5], [e], span=10)


# ---------------------------------------------------------------------------- subsets


def test_subset_is_balanced_nested_and_hashed(tmp_path: Path) -> None:
    """First-k per opponent/seat dir, numeric order, card metadata copied, hashes recorded."""
    src = tmp_path / "src"
    for d in ("iono-seat0", "iono-seat1"):
        (src / d).mkdir(parents=True)
        (src / d / "card_metadata.json").write_text("[]")
        for i in (0, 1, 2, 10):
            (src / d / f"game-{i}.jsonl").write_text(f"{d}{i}")
    m = subsets.make_subset(src, tmp_path / "k2", 2)
    assert m["games"] == 4
    names = sorted(p.name for p in (tmp_path / "k2/iono-seat0").glob("game-*"))
    assert names == ["game-0.jsonl", "game-1.jsonl"]  # numeric, not lexicographic (10 excluded)
    assert (tmp_path / "k2/iono-seat1/card_metadata.json").exists()
    assert all(len(e["sha256"]) == 64 for e in m["entries"])  # type: ignore[union-attr]
    with pytest.raises(ValueError):
        subsets.make_subset(src, tmp_path / "k9", 9)


# ---------------------------------------------------------------------------- statistics


def test_wilson_interval() -> None:
    """Known values and edge cases of the Wilson score interval."""
    lo, hi = wilson(50, 100)
    assert lo == pytest.approx(0.4038, abs=1e-3) and hi == pytest.approx(0.5962, abs=1e-3)
    assert wilson(0, 10)[0] == 0.0 and wilson(10, 10)[1] == 1.0


def test_pair_table_counts_both_seats(tmp_path: Path) -> None:
    """Results are attributed to the right agent regardless of seat; draws count half."""
    games = [
        dict(a="x", b="y", result=0, agent_errors=0, engine_errors=0),  # x (seat 0) wins
        dict(a="y", b="x", result=1, agent_errors=0, engine_errors=0),  # x (seat 1) wins
        dict(a="x", b="y", result=2, agent_errors=0, engine_errors=0),  # draw
    ]
    path = tmp_path / "games.jsonl"
    path.write_text("\n".join(json.dumps(g) for g in games))
    t = {(r["agent"], r["opponent"]): r for r in pair_table(path)}
    assert t[("x", "y")]["wins"] == 2 and t[("x", "y")]["draws"] == 1
    assert t[("x", "y")]["win_rate"] == pytest.approx(2.5 / 3)
    assert t[("y", "x")]["win_rate"] == pytest.approx(0.5 / 3)


def test_roster_and_promotion_rule() -> None:
    """Model files map to agents by suffix; promotion needs LCB ≥ champion mean, no regressions."""
    roster = build_roster({"g": "m.gbdt", "t": "m.bin"})
    assert (
        roster["g"]["agent"] == "mega_lucario_gbdt"
        and roster["t"]["agent"] == "mega_lucario_transformer"
    )
    assert "lucario_rule" in roster
    summary = dict(
        ratings=[dict(agent="new", mu=1100, lcb=1060), dict(agent="old", mu=1050, lcb=1030)],
        pairs=[
            dict(agent="new", opponent="iono", win_rate=0.70, ci95=[0.62, 0.77]),
            dict(agent="old", opponent="iono", win_rate=0.60, ci95=[0.52, 0.68]),
        ],
    )
    assert promote(summary, "new", "old")["promote"] is True
    summary["pairs"][0].update(win_rate=0.40, ci95=[0.33, 0.47])  # type: ignore[index]
    assert promote(summary, "new", "old")["promote"] is False


# ---------------------------------------------------------------------------- slurm


def test_slurm_render_uses_own_account_and_no_srun() -> None:
    """Rendered jobs use the user's account/partition, arrays for seeds, and call python directly."""
    cfg = config.load(ROOT / "configs/exp/A/01_gbdt_data_scale.yaml")
    text = slurm.render(cfg, Path("configs/x.yaml"), Path("/home/u/ptcg-rl"), [0, 1, 2])
    assert "#SBATCH -A 22-stud-2627-z" in text and "#SBATCH -p student" in text
    assert "#SBATCH --array=0,1,2" in text and "--mem=192G" in text
    assert "srun " not in text.replace("# Python is called directly: srun", "")
    assert "--export" not in text


# ---------------------------------------------------------------------------- health


def _cycle(tmp_path: Path, **over: object) -> Path:
    """Write a synthetic, healthy PPO cycle; keyword overrides inject faults."""
    c = tmp_path / "cycle-000"
    (c / "rollout").mkdir(parents=True)
    (c / "models").mkdir()
    (c / "validation").mkdir()
    (c / "validation/report.json").write_text("{}")
    rng = np.random.default_rng(0)
    games = [
        dict(opponent=o, learner_seat=s, result=int(rng.integers(0, 2)), steps=100)
        for o in ("iono", "dragapult")
        for s in (0, 1)
        for _ in range(30)
    ]
    rollout = dict(
        arena_results=games,
        temperature=over.get("temperature", 1.0),
        audit=dict(
            max_abs_errors=dict(logp=over.get("logp_error", 1e-7), value=1e-8, entropy=1e-7)
        ),
        collection=dict(seed=1, sample_seed=2),
    )
    (c / "rollout/manifest.json").write_text(json.dumps(rollout))
    kl = float(over.get("kl", 0.004))  # type: ignore[arg-type]
    log = [
        dict(
            approximate_kl=kl,
            clip_fraction=0.08,
            ratio_p99=1.3,
            gradient_norm=1.0 + 0.1 * i,
            update_ratio=1e-4,
            loss=0.1,
            entropy=0.9,
            value_loss=0.3,
        )
        for i in range(8)
    ]
    training = dict(
        updates_log=log,
        early_stopped=bool(over.get("early_stopped", False)),
        parameter_delta_l2=0.5,
        heldout_global_approximate_kl=float(over.get("heldout_kl", 0.004)),  # type: ignore[arg-type]
        health_inputs=dict(
            raw_advantage=dict(mean=0.0, std=0.5, nonfinite=int(over.get("nan", 0))),  # type: ignore[arg-type]
            return_range=[-1.0, 1.0],
            explained_variance_before=0.3,
            explained_variance_after_heldout=0.35,
            value_ece_heldout=0.05,
            entropy_behavior_heldout=0.9,
            entropy_updated_heldout=0.85,
        ),
    )
    if over.get("no_hooks"):
        training.pop("updates_log")
    if over.get("no_heldout_kl"):
        training.pop("heldout_global_approximate_kl")
    (c / "models/training.json").write_text(json.dumps(training))
    (c / "canary.json").write_text(
        json.dumps(dict(teacher_agreement=0.8, illegal_pick_rate=float(over.get("illegal", 0.0))))
    )  # type: ignore[arg-type]
    return c


def _status(report: dict[str, object], name: str) -> str:
    """Status of one named check."""
    return next(c["status"] for c in report["checks"] if c["check"] == name)  # type: ignore[union-attr, index]


def test_health_healthy_cycle_passes(tmp_path: Path) -> None:
    """A clean synthetic cycle passes every check and allows promotion."""
    r = health.check_cycle(_cycle(tmp_path), config.HealthThresholds())
    assert r["status"] == "pass", [c for c in r["checks"] if c["status"] != "pass"]  # type: ignore[union-attr]
    assert (tmp_path / "cycle-000/health.json").exists()


@pytest.mark.parametrize(
    ("fault", "check"),
    [
        (dict(temperature=0.8), "rollout_temperature"),
        (dict(logp_error=2e-4), "behavior_audit"),
        (dict(kl=0.05), "approx_kl_per_update"),
        (dict(heldout_kl=0.03), "heldout_kl"),
        (dict(nan=3), "gae_sanity"),
        (dict(illegal=0.01), "illegal_picks"),
        (dict(no_hooks=True), "health_hooks_present"),
        (dict(no_heldout_kl=True), "heldout_kl"),
    ],
)
def test_health_injected_faults_fail(tmp_path: Path, fault: dict[str, object], check: str) -> None:
    """Each injected fault is caught by its check and blocks promotion."""
    r = health.check_cycle(_cycle(tmp_path, **fault), config.HealthThresholds())
    assert _status(r, check) == "fail"
    assert r["promote_allowed"] is False


def test_health_accepts_float32_rounding(tmp_path: Path) -> None:
    """An error the collector's relative tolerance allows (seen: 2.08e-5) does not stop a run."""
    r = health.check_cycle(_cycle(tmp_path, logp_error=2.08e-5), config.HealthThresholds())
    assert _status(r, "behavior_audit") == "pass"


def test_health_small_step_warns(tmp_path: Path) -> None:
    """A held-out KL far below target is a warning (LR probably too small), not a failure."""
    r = health.check_cycle(_cycle(tmp_path, heldout_kl=1e-5), config.HealthThresholds())
    assert _status(r, "heldout_kl") == "warn" and r["promote_allowed"] is True


def test_code_sha256_tracks_content(tmp_path: Path) -> None:
    """The code hash changes with file content, not with mtime or unrelated files."""
    from ptcg_exp.tracking import code_sha256

    (tmp_path / "src").mkdir()
    (tmp_path / "configs").mkdir()
    f = tmp_path / "src" / "a.py"
    f.write_text("x = 1\n")
    h1 = code_sha256(tmp_path)
    (tmp_path / "src" / "notes.txt").write_text("ignored")
    assert code_sha256(tmp_path) == h1
    f.write_text("x = 2\n")
    assert code_sha256(tmp_path) != h1


@pytest.mark.skipif(shutil.which("zstd") is None, reason="zstd not installed")
def test_archive_replaces_dir_with_verified_tarball(tmp_path: Path) -> None:
    """archive() writes <dir>.tar.zst + .sha256, keeps every file, and removes the dir."""
    from ptcg_exp.run import archive

    d = tmp_path / "replays" / "iono-seat0"
    d.mkdir(parents=True)
    for i in range(5):
        (d / f"game-{i}.json").write_text(json.dumps({"game": i}))
    out = archive(tmp_path / "replays")
    assert out.name == "replays.tar.zst" and out.exists()
    assert (tmp_path / "replays.tar.zst.sha256").exists()
    assert not (tmp_path / "replays").exists()


def test_eval_labels_are_unique() -> None:
    """Learning-curve checkpoints get distinct roster labels from the final PPO model."""
    keys = ["gbdt_model", "transformer_bin", "ppo_bin", "ppo_c3_bin", "ppo_c7_bin"]
    labels = [k.rsplit("_", 1)[0] for k in keys]
    assert labels == ["gbdt", "transformer", "ppo", "ppo_c3", "ppo_c7"]


def _feature_dir(root: Path, games: list[str]) -> Path:
    """Minimal distillation-v2 feature dir with one train shard."""
    root.mkdir(parents=True)
    (root / "train-0000.npz").write_bytes(b"npz" + root.name.encode())
    (root / "train-0000.json").write_text("[]")
    manifest = dict(
        format="ptcg-distillation-v2",
        contract_id="c",
        teacher_model_id="t",
        teacher_model_sha256="s",
        feature_names=["f"],
        split_seed=1,
        splits=dict(
            train=dict(
                games=[dict(sha256=g) for g in games],
                shards=[dict(path="train-0000.npz", sha256="x")],
                forced_queries=2,
            )
        ),
    )
    (root / "manifest.json").write_text(json.dumps(manifest))
    return root


def test_merge_links_shards_and_rejects_shared_games(tmp_path: Path) -> None:
    """Merged dir has tagged hard links and summed counts; a shared game is refused."""
    from ptcg_exp.features_merge import merge

    a = _feature_dir(tmp_path / "a", ["g1", "g2"])
    b = _feature_dir(tmp_path / "b", ["g3"])
    m = merge({"base": a, "dagger_student": b}, tmp_path / "m")
    train = m["splits"]["train"]
    assert len(train["games"]) == 3 and train["forced_queries"] == 4
    assert {s["path"] for s in train["shards"]} == {
        "base-train-0000.npz",
        "dagger_student-train-0000.npz",
    }
    assert (tmp_path / "m/base-train-0000.npz").stat().st_ino == (
        a / "train-0000.npz"
    ).stat().st_ino
    c = _feature_dir(tmp_path / "c", ["g2"])
    with pytest.raises(ValueError, match="two sources"):
        merge({"base": a, "dup": c}, tmp_path / "m2")


def test_agent_for_infers_deck_and_kind() -> None:
    """Held-out opponents of other decks map to their own arena agents."""
    from ptcg_exp.evaluate import agent_for

    assert agent_for("outputs/mega_lucario/scale/model.gbdt") == "mega_lucario_gbdt"
    assert agent_for("runs/x/distill/model/model.bin") == "mega_lucario_transformer"
    assert agent_for("outputs/dragapult/heldout/model/model.gbdt") == "dragapult_gbdt"
    assert agent_for("outputs/mega_abomasnow/heldout/model/model.gbdt") == "mega_abomasnow_gbdt"


def test_health_early_stopped_kl_spike_warns(tmp_path: Path) -> None:
    """A minibatch KL spike that triggered the in-loop early stop warns instead of failing."""
    r = health.check_cycle(_cycle(tmp_path, kl=0.05, early_stopped=True), config.HealthThresholds())
    assert _status(r, "approx_kl_per_update") == "warn"


def test_late_ppo_fields_keep_run_ids() -> None:
    """Fields added after C/01 (league, kl_early_stop) don't change earlier run IDs."""
    assert config.load(ROOT / "configs/exp/C/01_ppo_baseline.yaml").config_hash()[:8] == "ba1b0384"
    cfg = config.load(ROOT / "configs/exp/C/01_ppo_baseline.yaml")
    assert cfg.stages.ppo is not None
    cfg.stages.ppo.kl_early_stop = 2.0
    assert cfg.config_hash()[:8] != "ba1b0384"


def test_league_roster_selects_and_weights(tmp_path: Path) -> None:
    """Recent + evenly spaced older snapshots; PFSP upweights opponents the learner loses to."""
    from ptcg_exp.run import DEFAULT_OPPONENTS, league_roster

    snaps = {f"snap_c{k:03d}": tmp_path / f"{k}.bin" for k in range(10)}
    lg = config.League(recent=3, older=2)
    r = league_roster(snaps, lg, {})
    assert list(r["models"]) == ["snap_c000", "snap_c003", "snap_c007", "snap_c008", "snap_c009"]
    assert r["opponents"][: len(DEFAULT_OPPONENTS)] == list(DEFAULT_OPPONENTS)
    assert set(r["weights"].values()) == {1.0}
    pf = league_roster(
        snaps, config.League(recent=1, older=0, pfsp=True), {"iono": 0.9, "self": 0.3}
    )
    assert pf["weights"]["iono"] == pytest.approx(0.2)  # floor
    assert pf["weights"]["self"] == pytest.approx(0.7)
    assert pf["weights"]["snap_c009"] == pytest.approx(0.5)  # unseen: win rate 0.5
    assert list(league_roster({}, lg, {})["models"]) == []


def test_cycle_metrics_flattens_saved_cycle(tmp_path: Path) -> None:
    """training/health/canary files become flat scalar keys; dict values are averaged."""
    from ptcg_exp.cycle_metrics import cycle_metrics

    cycle = tmp_path / "ppo/cycle-003"
    (cycle / "models").mkdir(parents=True)
    (cycle / "models/training.json").write_text(
        json.dumps(
            dict(
                mean_metrics=dict(approximate_kl=0.004, entropy=0.7),
                heldout_global_approximate_kl=0.003,
                early_stopped=True,
            )
        )
    )
    (cycle / "health.json").write_text(
        json.dumps(
            dict(
                status="warn",
                checks=[
                    dict(check="value_ece", value=0.12),
                    dict(
                        check="win_rate_per_opponent_seat", value={"a/seat0": 0.2, "a/seat1": 0.4}
                    ),
                    dict(check="seeds_recorded", value="ok"),
                ],
            )
        )
    )
    m = cycle_metrics(cycle)
    assert m["cycle"] == 3.0
    assert m["train/approximate_kl"] == 0.004
    assert m["heldout/heldout_global_approximate_kl"] == 0.003
    assert m["train/early_stopped"] == 1.0
    assert m["health/status"] == 1.0
    assert abs(m["health/win_rate_per_opponent_seat"] - 0.3) < 1e-12
    assert "health/seeds_recorded" not in m


def test_wandb_id_is_stable() -> None:
    """Live logging and backfill must address the same W&B run."""
    from ptcg_exp.tracking import wandb_id

    assert wandb_id("C-ppo_baseline-s0-ba1b0384") == wandb_id("C-ppo_baseline-s0-ba1b0384")
    assert wandb_id("a") != wandb_id("b") and len(wandb_id("a")) == 16


# ---------------------------------------------------------------------------- baseline B0

FAKE_ARENA = """#!/usr/bin/env python3
import json, sys
a = sys.argv
n, seed = int(a[a.index("--games") + 1]), int(a[a.index("--seed") + 1])
for i in range(n):
    s = seed + i
    print(json.dumps(dict(game=i, result=s % 3 % 2, steps=10, agent_errors=0, engine_errors=0)))
"""


def _arena(tmp_path: Path, deals: str, focus: list[str] | None) -> list[dict[str, int | str]]:
    sys.path.insert(0, str(ROOT / "src/tools"))
    from rating_arena import collect  # type: ignore[import-not-found]

    binary = tmp_path / "arena"
    binary.write_text(FAKE_ARENA)
    binary.chmod(0o755)
    entries = {n: dict(agent="mega_lucario", deck="mega_lucario") for n in ("a", "b", "c", "d")}
    out = tmp_path / f"{deals}-{bool(focus)}"
    collect(binary, out, entries, 4, seed=1000, workers=1, deals=deals, focus=focus)
    return [json.loads(x) for x in (out / "games.jsonl").read_text().splitlines()]


def test_arena_shared_deals_are_roster_independent(tmp_path: Path) -> None:
    """arena_v1: every pair gets the same seeds; rating_v1 strides them by pair index."""
    shared = _arena(tmp_path, "shared", None)
    by_pair: dict[tuple[int | str, int | str], list[int]] = {}
    for r in shared:
        by_pair.setdefault((r["a"], r["b"]), []).append(int(r["seed"]))
    assert len(by_pair) == 12 and all(sorted(v) == [1000, 1001] for v in by_pair.values())
    stride = {r["seed"] for r in _arena(tmp_path, "pair_stride", None)}
    assert 1_000_000 + 1000 in stride  # second pair starts one stride later


def test_arena_focus_keeps_only_focus_pairs(tmp_path: Path) -> None:
    """Focus labels restrict the schedule to their own pairs."""
    games = _arena(tmp_path, "shared", ["a"])
    assert {(r["a"], r["b"]) for r in games} == {
        ("a", "b"),
        ("b", "a"),
        ("a", "c"),
        ("c", "a"),
        ("a", "d"),
        ("d", "a"),
    }


def test_eval_focus_keeps_existing_run_ids() -> None:
    """The new eval `focus` field is left out of the hash at its default."""
    cfg = config.load(ROOT / "configs/exp/C/06b_sprint3_eval_2k.yaml")
    assert cfg.config_hash()[:8] == "3b8e886f"


def _games(tmp_path: Path, name: str, agent: str, results: dict[str, list[int]]) -> Path:
    """arena_v1-style corpus: `agent` vs each opponent, results seen from `agent`."""
    d = tmp_path / name
    d.mkdir()
    s0 = seeds.eval_seed("arena_v1")
    (d / "manifest.json").write_text(
        json.dumps(dict(seed=s0, schedule="same game seeds for both seats and every pair"))
    )
    rows = []
    for opp, res in results.items():
        for i, r in enumerate(res):  # r: 1 win, 0 loss, 2 draw (agent's view)
            for seat in (0, 1):
                a, b = (agent, opp) if seat == 0 else (opp, agent)
                result = 2 if r == 2 else (seat if r == 1 else 1 - seat)
                rows.append(
                    dict(a=a, b=b, seed=s0 + i, result=result, agent_errors=0, engine_errors=0)
                )
    (d / "games.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    return d / "games.jsonl"


def test_reference_round_trip_and_paired_compare(tmp_path: Path) -> None:
    """References round-trip; a candidate winning 10% more deals is 'better'."""
    base = [1, 0, 1, 0, 2, 1, 0, 0, 1, 1] * 20
    cand = [1 if i % 10 == 1 else r for i, r in enumerate(base)]  # wins 20 more deals
    opps = {o: base for o in compare.OPPONENTS}
    ref_games = _games(tmp_path, "ref", "b0_ppo", opps)
    ref = compare.reference(ref_games, "b0_ppo")
    (tmp_path / "ref.json").write_text(json.dumps(ref))
    loaded = compare.load_reference(tmp_path / "ref.json")
    assert loaded == compare.outcomes(ref_games, "b0_ppo")
    cand_games = _games(tmp_path, "cand", "x", {o: cand for o in compare.OPPONENTS})
    res = compare.compare(compare.outcomes(cand_games, "x"), loaded, "x")
    assert res["pooled"]["diff"] == pytest.approx(0.1)
    assert res["pooled"]["verdict"] == "better" and not res["regressions"]
    one = next(iter(res["opponents"].values()))
    assert one["se"] < one["unpaired_se"]  # pairing removes shared deal luck


def test_compare_refuses_non_arena_v1(tmp_path: Path) -> None:
    """Corpora with roster-dependent deals cannot be paired."""
    g = _games(tmp_path, "old", "x", {"lucario_rule": [1, 0]})
    (g.parent / "manifest.json").write_text(json.dumps(dict(seed=1, schedule="pair stride")))
    with pytest.raises(ValueError, match="arena_v1"):
        compare.reference(g, "x")


def test_power_formulas() -> None:
    """Games-needed formulas match the textbook numbers."""
    assert power.games_one_rate(0.02) == pytest.approx(4906, abs=5)
    assert power.games_one_rate(0.05) == pytest.approx(785, abs=5)
    assert power.games_two_rates(0.55, 0.53) == pytest.approx(9700, rel=0.02)
    # perfectly uncorrelated paired design equals the two-rate design at p = 0.5
    assert power.games_paired(0.02, (2 * 0.25) ** 0.5) == pytest.approx(
        power.games_two_rates(0.5, 0.48), rel=0.01
    )


def test_baseline_freeze_and_verify(tmp_path: Path) -> None:
    """Freeze copies and locks hashes; verify catches a changed file."""
    b = baseline.Baseline(
        name="b0",
        root="frozen",
        seeds=[0, 1],
        files={"shared.bin": "src/m.bin", "s{seed}/p.bin": "src/p{seed}.bin"},
        stages={},
    )
    (tmp_path / "src").mkdir()
    for f in ("m.bin", "p0.bin", "p1.bin"):
        (tmp_path / "src" / f).write_text(f)
    lock = tmp_path / "lock.json"
    hashes = baseline.freeze(b, tmp_path, lock)
    assert set(hashes) == {"shared.bin", "s0/p.bin", "s1/p.bin"}
    assert baseline.verify(b, tmp_path, lock) == []
    frozen = tmp_path / "frozen/s1/p.bin"
    frozen.chmod(0o644)
    frozen.write_text("changed")
    assert baseline.verify(b, tmp_path, lock) == ["changed: s1/p.bin"]


def test_repo_b0_manifest_matches_lock() -> None:
    """The committed lock lists exactly the manifest's files."""
    b = baseline.load()
    if baseline.LOCK.exists():
        locked = json.loads(baseline.LOCK.read_text())["files"]
        assert set(locked) == set(b.expand())


def test_combine_seeds_uses_seed_spread() -> None:
    """Tight per-seed CIs but disagreeing seeds → no detectable difference across seeds."""
    res = [dict(pooled=dict(diff=d, se=0.004)) for d in (0.03, -0.01, 0.01)]
    out = compare.combine_seeds(res)
    assert out["ci95_deals"][0] > 0 and out["verdict"] == "no detectable difference"
    agree = compare.combine_seeds(
        [dict(pooled=dict(diff=d, se=0.004)) for d in (0.05, 0.06, 0.055)]
    )
    assert agree["verdict"] == "better"


def test_c07_c08_c09_hashes_and_roster_and_observability(tmp_path: Path) -> None:
    """Late PPO fields keep C/01 and C/07 hashes intact; custom pools & shaping metrics work."""
    from ptcg_exp.cycle_metrics import cycle_metrics
    from ptcg_exp.evaluate import agent_for
    from ptcg_exp.run import DEFAULT_OPPONENTS, build_ppo_roster

    assert config.load(ROOT / "configs/exp/C/01_ppo_baseline.yaml").config_hash()[:8] == "ba1b0384"
    assert (
        config.load(ROOT / "configs/exp/C/07_ppo_control_100.yaml").config_hash()[:8] == "c84fc94d"
    )
    assert agent_for("baselines/b0/opponents/dragapult/model.gbdt") == "dragapult_gbdt"
    assert agent_for("baselines/b0/opponents/iono/model.gbdt") == "iono_gbdt"
    assert agent_for("baselines/b0/opponents/mega_abomasnow/model.gbdt") == "mega_abomasnow_gbdt"
    roster = build_ppo_roster(
        base_opponents=list(DEFAULT_OPPONENTS),
        extra_models={"dragapult_gbdt": tmp_path / "d.gbdt", "iono_gbdt": tmp_path / "i.gbdt"},
        extra_agents={"dragapult_gbdt": "dragapult_gbdt", "iono_gbdt": "iono_gbdt"},
        weight_overrides={"dragapult_gbdt": 2.0},
        snapshots={},
        league=None,
        win_rates={},
    )
    assert roster["agents"] == {"dragapult_gbdt": "dragapult_gbdt", "iono_gbdt": "iono_gbdt"}
    assert roster["weights"]["dragapult_gbdt"] == 2.0  # type: ignore[index]
    assert roster["weights"]["iono_gbdt"] == 1.0  # type: ignore[index]
    # Observability: per-opponent win rates and reward_shaping flow into cycle_metrics.
    cycle = tmp_path / "ppo/cycle-001"
    (cycle / "models").mkdir(parents=True)
    (cycle / "models/training.json").write_text(
        json.dumps(
            dict(
                mean_metrics=dict(approximate_kl=0.003),
                reward_shaping=dict(mean_prizes_taken_win=5.2, mean_prizes_taken_loss=2.1),
                timings=dict(updates=12.5),
            )
        )
    )
    (cycle / "health.json").write_text(
        json.dumps(
            dict(
                status="pass",
                checks=[
                    dict(
                        check="win_rate_per_opponent_seat",
                        value={"dragapult_gbdt/seat0": 0.6, "dragapult_gbdt/seat1": 0.8},
                    )
                ],
            )
        )
    )
    m = cycle_metrics(cycle)
    assert m["shaping/mean_prizes_taken_win"] == pytest.approx(5.2)
    assert m["timing/updates"] == pytest.approx(12.5)
    assert m["opp_winrate/dragapult_gbdt"] == pytest.approx(0.7)
    # GAE sanity allows lambda-return overshoot up to 1 + 6*prize_reward when shaping is active,
    # while still failing unshaped runs whose returns exceed 1.0.
    c_shaped = _cycle(tmp_path / "shaped")
    tpath = c_shaped / "models/training.json"
    tdata = json.loads(tpath.read_text())
    tdata["health_inputs"]["return_range"] = [-1.0, 1.08]
    tpath.write_text(json.dumps(tdata))
    assert _status(health.check_cycle(c_shaped, config.HealthThresholds()), "gae_sanity") == "fail"
    tdata["reward_shaping"] = {"prize_reward": 0.05}
    tpath.write_text(json.dumps(tdata))
    assert _status(health.check_cycle(c_shaped, config.HealthThresholds()), "gae_sanity") == "pass"
