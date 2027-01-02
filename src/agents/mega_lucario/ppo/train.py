"""One-pass clipped PPO update; behavior verification and complete per-seat GAE."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch.nn import functional as F

from agents.mega_lucario.ppo.binrollout import gather
from agents.mega_lucario.ppo.hand import (
    GlobalCapture,
    HandHead,
    check_hand_data,
    hand_loss,
    hand_targets,
    init_output_bias,
)
from agents.mega_lucario.ppo.rollout import (
    DeviceBatcher,
    audit_behavior,
    compute_gae,
    joint_stats,
    select_decisions,
)
from agents.mega_lucario.replay import sha256

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Any

    from numpy.typing import NDArray

    from agents.mega_lucario.transformer.model import ObservationTransformer


def load_rollout(
    directory: Path, contract_id: str, behavior_id: str
) -> tuple[dict[str, NDArray[Any]], dict[str, Any]]:
    """Validate rollout identity and arrays before loading data for PPO."""
    manifest = json.loads((directory / "manifest.json").read_text())
    if (
        manifest["format"] != "ptcg-ppo-rollout-v1"
        or manifest["contract_id"] != contract_id
        or manifest["behavior_sha256"] != behavior_id
    ):
        raise ValueError("Rollout does not belong to this checkpoint/contract")
    if (
        sha256(directory / "rollout.npz") != manifest["arrays_sha256"]
        or sha256(directory / "decisions.json") != manifest["decisions_sha256"]
    ):
        raise ValueError("Rollout checksum mismatch")
    with np.load(directory / "rollout.npz", allow_pickle=False) as arrays:
        data = {k: arrays[k] for k in arrays.files}
    if not np.isfinite(manifest["temperature"]) or manifest["temperature"] <= 0:
        raise ValueError("Invalid rollout temperature")
    for key in ("sizes", "targets", "decision_offsets", "query_offsets", "episode", "step"):
        if not np.issubdtype(data[key].dtype, np.integer):
            raise ValueError("Rollout indices must be integers")
    if data["done"].dtype != np.bool_:
        raise ValueError("Terminal mask must be boolean")
    n = len(data["old_logp"])
    q = len(data["sizes"])
    if manifest["decisions"] != n:
        raise ValueError("Rollout decision count mismatch")
    if (
        n < 1
        or data["decision_offsets"].shape != (n + 1,)
        or data["query_offsets"].shape != (q + 1,)
    ):
        raise ValueError("Invalid rollout offsets")
    if (
        data["decision_offsets"][0] != 0
        or data["decision_offsets"][-1] != q
        or np.any(np.diff(data["decision_offsets"]) < 1)
    ):
        raise ValueError("Invalid decision/query alignment")
    if (
        data["query_offsets"][0] != 0
        or data["query_offsets"][-1] != len(data["x"])
        or not np.array_equal(np.diff(data["query_offsets"]), data["sizes"])
    ):
        raise ValueError("Invalid feature/query alignment")
    if (
        data["targets"].shape != (q,)
        or np.any(data["sizes"] < 1)
        or np.any(data["targets"] < 0)
        or np.any(data["targets"] >= data["sizes"])
    ):
        raise ValueError("Invalid PPO action")
    for key in ("old_logp", "old_value", "old_entropy", "reward", "done", "episode", "step"):
        if data[key].shape != (n,):
            raise ValueError("Invalid decision scalar count")
    if any(
        not np.isfinite(data[key]).all()
        for key in ("x", "old_logp", "old_value", "old_entropy", "reward")
    ):
        raise ValueError("Non-finite PPO data")
    if (
        np.any(data["old_logp"] > 1e-8)
        or np.any(abs(data["old_value"]) > 1 + 1e-8)
        or np.any(data["old_entropy"] < 0)
    ):
        raise ValueError("Invalid behavior statistics")
    if (
        np.any(data["reward"][~data["done"]] != 0)
        or not np.isin(data["reward"][data["done"]], [-1, 0, 1]).all()
    ):
        raise ValueError("Invalid terminal rewards")
    return data, manifest


SCALARS = ("old_logp", "old_value", "old_entropy", "reward", "done", "episode", "step")


def load_binary_rollout(
    directory: Path, contract_id: str, behavior_id: str
) -> tuple[dict[str, NDArray[Any]], dict[str, Any], list[Path]]:
    """Validate a binary rollout's identity and decision index (tokens stay on disk)."""
    manifest = json.loads((directory / "manifest.json").read_text())
    if (
        manifest["format"] != "ptcg-ppo-rollout-v2"
        or manifest["contract_id"] != contract_id
        or manifest["behavior_sha256"] != behavior_id
    ):
        raise ValueError("Rollout does not belong to this checkpoint/contract")
    if sha256(directory / "index.npz") != manifest["index_sha256"]:
        raise ValueError("Rollout checksum mismatch")
    paths = [Path(f["path"]) for f in manifest["bin_files"]]
    if any(
        not p.exists() or p.stat().st_size != f["bytes"]
        for p, f in zip(paths, manifest["bin_files"], strict=True)
    ):
        raise ValueError("Rollout chunk missing or resized")
    with np.load(directory / "index.npz", allow_pickle=False) as arrays:
        index = {k: arrays[k] for k in arrays.files}
    if not np.isfinite(manifest["temperature"]) or manifest["temperature"] <= 0:
        raise ValueError("Invalid rollout temperature")
    n = len(index["old_logp"])
    if manifest["decisions"] != n or any(index[k].shape != (n,) for k in SCALARS):
        raise ValueError("Rollout decision count mismatch")
    if index["done"].dtype != np.bool_ or not np.issubdtype(index["episode"].dtype, np.integer):
        raise ValueError("Invalid rollout index types")
    if any(
        not np.isfinite(index[key]).all()
        for key in ("old_logp", "old_value", "old_entropy", "reward")
    ):
        raise ValueError("Non-finite PPO data")
    if (
        np.any(index["old_logp"] > 1e-8)
        or np.any(abs(index["old_value"]) > 1 + 1e-8)
        or np.any(index["old_entropy"] < 0)
    ):
        raise ValueError("Invalid behavior statistics")
    prize_reward = float(manifest.get("prize_reward", 0.0))
    if prize_reward == 0.0:
        if (
            np.any(index["reward"][~index["done"]] != 0)
            or not np.isin(index["reward"][index["done"]], [-1, 0, 1]).all()
        ):
            raise ValueError("Invalid terminal rewards")
    else:
        if not np.isfinite(prize_reward) or not 0.0 < prize_reward <= 1.0 / 6.0 + 1e-12:
            raise ValueError("Invalid prize_reward in rollout manifest")
        if (
            np.any(index["reward"][~index["done"]] < -1e-8)
            or np.any(index["reward"][~index["done"]] > 6 * prize_reward + 1e-8)
            or np.any(np.abs(index["reward"][index["done"]]) > 1.0 + 1e-8)
        ):
            raise ValueError("Invalid shaped rewards")
    return index, manifest, paths


def clipped_loss(
    new_logp: torch.Tensor,
    value: torch.Tensor,
    entropy: torch.Tensor,
    old_logp: torch.Tensor,
    old_value: torch.Tensor,
    advantage: torch.Tensor,
    returns: torch.Tensor,
    config: dict[str, Any],
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute clipped policy and value objectives with entropy regularization."""
    log_ratio = new_logp - old_logp
    ratio = log_ratio.exp()
    policy = -torch.minimum(
        ratio * advantage, ratio.clamp(1 - config["clip"], 1 + config["clip"]) * advantage
    ).mean()
    clipped_value = old_value + (value - old_value).clamp(
        -config["value_clip"], config["value_clip"]
    )
    value_loss = (
        0.5 * torch.maximum((value - returns).square(), (clipped_value - returns).square()).mean()
    )
    loss = (
        policy
        + config["value_coefficient"] * value_loss
        - config["entropy_coefficient"] * entropy.mean()
    )
    stats = dict(
        loss=loss,
        policy_loss=policy,
        value_loss=value_loss,
        entropy=entropy.mean(),
        approximate_kl=(ratio - 1 - log_ratio).mean(),
        clip_fraction=((ratio - 1).abs() > config["clip"]).float().mean(),
        # Health diagnostics: ratio tails reveal outlier decisions the mean KL hides.
        ratio_min=ratio.detach().min(),
        ratio_max=ratio.detach().max(),
        ratio_p01=torch.quantile(ratio.detach().float(), 0.01),
        ratio_p99=torch.quantile(ratio.detach().float(), 0.99),
    )
    return loss, stats


def distribution_targets(returns: torch.Tensor) -> torch.Tensor:
    """Linear interpolation onto the 51-bin support, clamped at terminal bounds."""
    position = (returns.clamp(-1, 1) + 1) * 25
    lower = position.floor().long()
    upper = position.ceil().long()
    fraction = position - lower
    target = returns.new_zeros((len(returns), 51))
    target.scatter_add_(1, lower[:, None], (1 - fraction)[:, None])
    target.scatter_add_(1, upper[:, None], fraction[:, None])
    return target


def train(
    model: ObservationTransformer,
    payload: dict[str, Any],
    checkpoint: Path,
    rollout: Path,
    output: Path,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Update PPO from a verified rollout, retaining held-out decisions for KL checks."""
    if output.exists() and any(output.iterdir()):
        raise ValueError("Update output must be empty")
    if config.get("epochs") != 1:
        raise ValueError("This PPO profile uses one epoch per fresh rollout")
    positive = ("batch_size", "learning_rate", "max_grad_norm", "updates")
    if any(not np.isfinite(config[k]) or config[k] <= 0 for k in positive):
        raise ValueError("Invalid positive PPO settings")
    if (
        not 0 <= config["gamma"] <= 1
        or not 0 <= config["gae_lambda"] <= 1
        or not 0 < config["clip"] < 1
        or not 0 < config["value_clip"] < 1
    ):
        raise ValueError("Invalid PPO clip/GAE settings")
    if any(
        not np.isfinite(config[k]) or config[k] < 0
        for k in ("value_coefficient", "entropy_coefficient", "weight_decay")
    ):
        raise ValueError("Invalid loss coefficients")
    torch.set_num_threads(1)
    torch.manual_seed(config["seed"])
    rng = np.random.default_rng(config["seed"])
    timings: dict[str, float] = {}
    stage = time.monotonic()
    behavior_id = sha256(checkpoint)
    fmt = json.loads((rollout / "manifest.json").read_text())["format"]
    features: Callable[[NDArray[np.integer[Any]]], dict[str, NDArray[Any]]]
    if fmt == "ptcg-ppo-rollout-v2":
        scalars, manifest, paths = load_binary_rollout(rollout, payload["contract_id"], behavior_id)

        def features(indices: NDArray[np.integer[Any]]) -> dict[str, NDArray[Any]]:
            return gather(scalars, paths, indices)

    else:
        scalars, manifest = load_rollout(rollout, payload["contract_id"], behavior_id)
        if scalars["x"].ndim != 2 or scalars["x"].shape[1] != len(payload["feature_names"]):
            raise ValueError("PPO feature width mismatch")

        def features(indices: NDArray[np.integer[Any]]) -> dict[str, NDArray[Any]]:
            return select_decisions(scalars, indices)

    decisions = len(scalars["old_logp"])
    timings["load"] = time.monotonic() - stage
    # The collection's behavior audit is bound to this rollout (manifest sha above); the full
    # C++/Python parity gate runs on code changes (ppo/scripts/parity.py), not every cycle.
    stage = time.monotonic()
    if config.get("reaudit") or "audit" not in manifest:
        audit = dict(
            audit_behavior(
                model,
                features(np.arange(decisions)),
                manifest["temperature"],
                threads=config.get("audit_threads", 1),
            ),
            source="recomputed in train",
        )
    else:
        audit = dict(manifest["audit"], source="rollout manifest")
    timings["audit"] = time.monotonic() - stage
    stage = time.monotonic()
    advantages, returns = compute_gae(
        scalars["old_value"],
        scalars["reward"],
        scalars["done"],
        scalars["episode"],
        scalars["step"],
        config["gamma"],
        config["gae_lambda"],
    )
    raw_advantage = dict(
        mean=float(advantages.mean()),
        std=float(advantages.std()),
        nonfinite=int((~np.isfinite(advantages)).sum()),
    )
    return_range = [float(returns.min()), float(returns.max())]
    explained_variance_before = float(
        1 - np.var(returns - scalars["old_value"]) / max(float(np.var(returns)), 1e-8)
    )
    timings["gae"] = time.monotonic() - stage
    stage = time.monotonic()
    holdout_count = min(config.get("holdout_decisions", 10000), max(1, len(advantages) // 10))
    if len(advantages) < 2 or holdout_count < 1:
        raise ValueError("At least two decisions and positive holdout required")
    heldout = np.linspace(0, len(advantages) - 1, holdout_count, dtype=int)
    training_indices = np.setdiff1d(np.arange(len(advantages)), heldout)
    advantages = (advantages - advantages[training_indices].mean()) / max(
        float(advantages[training_indices].std()), 1e-8
    )
    device = config["device"]
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    # On CUDA keep PyTorch's CPU-side work to one thread; on CPU use the configured threads.
    torch.set_num_threads(config.get("cpu_threads", 1) if device == "cpu" else 1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = model.float().to(device).train()
    before = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"]
    )
    if "optimizer_state" in payload:
        optimizer.load_state_dict(payload["optimizer_state"])
        for group in optimizer.param_groups:
            group.update(lr=config["learning_rate"], weight_decay=config["weight_decay"])
    # Optional auxiliary opponent-hand head (off unless hand_coefficient > 0); see ppo/hand.py.
    hand_coefficient = config.get("hand_coefficient", 0.0)
    head = head_optimizer = capture = None
    if hand_coefficient > 0:
        check_hand_data(scalars, len(advantages))
        head = HandHead().to(device).train()
        # A fresh head needs a far larger step than the pretrained policy (PPO lr is ~3e-5).
        hand_lr = config.get("hand_learning_rate", 1e-3)
        head_optimizer = torch.optim.AdamW(
            head.parameters(), lr=hand_lr, weight_decay=config["weight_decay"]
        )
        if "hand_head" in payload:
            head.load_state_dict(payload["hand_head"]["state_dict"])
            head_optimizer.load_state_dict(payload["hand_head"]["optimizer_state"])
            for group in head_optimizer.param_groups:
                group.update(lr=hand_lr, weight_decay=config["weight_decay"])
        else:
            init_output_bias(head, scalars, training_indices)
        capture = GlobalCapture(model.norm)
    order = rng.permutation(training_indices)
    reports = []
    early_stopped = False
    used = 0
    max_updates = min(
        config["updates"], (len(order) + config["batch_size"] - 1) // config["batch_size"]
    )
    timings["setup"] = time.monotonic() - stage
    # Tokens only for decisions this update can touch: the optimizer prefix of `order` and the
    # held-out set (about a third of a 5,000-game rollout at 128 x 1,024).
    stage = time.monotonic()
    needed = np.union1d(heldout, order[: max_updates * config["batch_size"]])
    local = np.full(decisions, -1, dtype=np.int64)
    local[needed] = np.arange(len(needed))
    batcher = DeviceBatcher(features(needed), device)
    timings["gather"] = time.monotonic() - stage
    stage = time.monotonic()
    print(
        f"PPO update start: {max_updates} updates from {len(training_indices)} "
        f"training decisions on {device}",
        flush=True,
    )
    for start in range(0, len(order), config["batch_size"]):
        if len(reports) >= config["updates"]:
            break
        indices = order[start : start + config["batch_size"]]
        optimizer.zero_grad(set_to_none=True)
        if head_optimizer is not None:
            head_optimizer.zero_grad(set_to_none=True)
        record = {}
        micro = config.get("micro_batch_size", 128)
        if micro < 1:
            raise ValueError("micro_batch_size must be positive")
        for chunk in range(0, len(indices), micro):
            rows = indices[chunk : chunk + micro]
            b = batcher(local[rows])
            if capture is not None:
                capture.clear()
            *stats, value_logits = joint_stats(model, b, manifest["temperature"], distribution=True)
            tensors = [
                torch.as_tensor(a[rows], device=device, dtype=torch.float32)
                for a in (scalars["old_logp"], scalars["old_value"], advantages, returns)
            ]
            loss, metrics = clipped_loss(*stats, *tensors, config)
            distribution_loss = (
                -(distribution_targets(tensors[-1]) * F.log_softmax(value_logits, -1))
                .sum(-1)
                .mean()
            )
            loss = loss + config["value_coefficient"] * distribution_loss
            if head is not None:
                target, valid = hand_targets(scalars, rows, device)
                guess = hand_loss(head(capture.first(b["first"])), target, valid)
                loss = loss + hand_coefficient * guess
                metrics["hand_loss"] = guess
            metrics.update(loss=loss, distribution_loss=distribution_loss)
            if any(not torch.isfinite(v).all() for v in metrics.values()):
                raise ValueError("Non-finite PPO loss")
            fraction = len(rows) / len(indices)
            (loss * fraction).backward()
            for k, v in metrics.items():
                record[k] = record.get(k, 0.0) + float(v.detach()) * fraction
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), config["max_grad_norm"], error_if_nonfinite=True
        )
        previous = [p.detach().clone() for p in model.parameters()]
        optimizer.step()
        if head_optimizer is not None:
            torch.nn.utils.clip_grad_norm_(head.parameters(), config["max_grad_norm"])
            head_optimizer.step()
        with torch.no_grad():
            step_sq = sum(
                float((p - q).square().sum()) for p, q in zip(model.parameters(), previous)
            )
            param_sq = sum(float(q.square().sum()) for q in previous)
        record["gradient_norm"] = float(norm)  # pre-clip total norm
        record["update_ratio"] = (step_sq / max(param_sq, 1e-30)) ** 0.5
        reports.append(record)
        used += len(indices)
        stop = config.get("kl_early_stop", 0.0)
        if stop and record["approximate_kl"] > stop * config.get("kl_target", 0.004):
            print(f"PPO KL early stop after {len(reports)} updates", flush=True)
            early_stopped = True
            break
        percent = 100 * len(reports) / max_updates
        print(
            f"PPO update progress: {len(reports)}/{max_updates} updates "
            f"({percent:.1f}%), decisions_used={used}/{len(training_indices)}",
            flush=True,
        )
    timings["updates"] = time.monotonic() - stage
    stage = time.monotonic()
    print("PPO heldout KL evaluation start", flush=True)
    with torch.no_grad():
        ratios = []
        log_deltas = []
        holdout_values = []
        holdout_entropy = []
        hand_sums = dict(loss=0.0, base=0.0, valid=0.0)
        if head is not None:
            head.eval()
            seen = scalars["hand_valid"][training_indices]
            rate = ((scalars["hand"][training_indices][seen] > 0).mean(0)).clip(1e-6, 1 - 1e-6)
            rate = torch.as_tensor(rate, device=device, dtype=torch.float32)
        model.eval()
        for start in range(0, len(heldout), config.get("micro_batch_size", 128)):
            rows = heldout[start : start + config.get("micro_batch_size", 128)]
            b = batcher(local[rows])
            if capture is not None:
                capture.clear()
            new_logp, new_value, new_entropy = joint_stats(model, b, manifest["temperature"])
            if head is not None:
                target, valid = hand_targets(scalars, rows, device)
                logits = head(capture.first(b["first"]))
                base = -(target * rate.log() + (1 - target) * (1 - rate).log()).mean(-1)
                hand_sums["loss"] += float((hand_loss(logits, target, valid) * valid.sum()))
                hand_sums["base"] += float((base * valid).sum())
                hand_sums["valid"] += float(valid.sum())
            holdout_values.extend(new_value.cpu().tolist())
            holdout_entropy.extend(new_entropy.cpu().tolist())
            delta = new_logp - torch.as_tensor(
                scalars["old_logp"][rows], device=device, dtype=new_logp.dtype
            )
            ratios.extend((delta.exp() - 1 - delta).cpu().tolist())
            log_deltas.extend((-delta).cpu().tolist())
        global_kl = float(np.mean(ratios))
        sampled_forward_kl = float(np.mean(log_deltas))
        held_returns = returns[heldout]
        held_values = np.asarray(holdout_values)
        explained_variance_after = float(
            1 - np.var(held_returns - held_values) / max(float(np.var(held_returns)), 1e-8)
        )
        bins = np.clip(((held_values + 1) / 2 * 10).astype(int), 0, 9)
        value_ece = float(
            sum(
                (bins == b).mean()
                * abs(held_values[bins == b].mean() - held_returns[bins == b].mean())
                for b in range(10)
                if (bins == b).any()
            )
        )
    timings["heldout"] = time.monotonic() - stage
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    delta = float(
        sum((state[k].double() - before[k].double()).square().sum() for k in state).sqrt()
    )
    if not reports or not np.isfinite(delta) or delta <= 0:
        raise ValueError("PPO did not make a finite weight update")
    report = dict(
        config=config,
        heldout_global_approximate_kl=global_kl,
        heldout_sampled_forward_kl=sampled_forward_kl,
        holdout_decisions=len(heldout),
        holdout_indices_sha256=hashlib.sha256(heldout.astype("<i8").tobytes()).hexdigest(),
        holdout_selection="uniform linspace in episode-step order; excluded from optimizer",
        training_decisions=len(training_indices),
        behavior_sha256=sha256(checkpoint),
        rollout_sha256=sha256(rollout / "manifest.json"),
        audit=audit,
        updates=len(reports),
        decisions_used=used,
        decisions_available=len(advantages),
        parameter_delta_l2=delta,
        optimizer_resumed="optimizer_state" in payload,
        mean_metrics={k: float(np.mean([r[k] for r in reports])) for k in reports[0]},
        last_metrics=reports[-1],
        updates_log=reports,
        early_stopped=early_stopped,
        health_inputs=dict(
            raw_advantage=raw_advantage,
            return_range=return_range,
            explained_variance_before=explained_variance_before,
            explained_variance_after_heldout=explained_variance_after,
            value_ece_heldout=value_ece,
            entropy_behavior_heldout=float(np.mean(scalars["old_entropy"][heldout])),
            entropy_updated_heldout=float(np.mean(holdout_entropy)),
        ),
        opponent_distribution=manifest["collection"],
        hand_heldout=(
            None
            if head is None
            else dict(
                loss=hand_sums["loss"] / max(hand_sums["valid"], 1.0),
                base_rate_loss=hand_sums["base"] / max(hand_sums["valid"], 1.0),
                decisions=int(hand_sums["valid"]),
            )
        ),
        hardware=torch.cuda.get_device_name(0) if device == "cuda" else "CPU",
        timings=timings,
        **({"reward_shaping": manifest["reward_shaping"]} if "reward_shaping" in manifest else {}),
    )
    # Keep initialization provenance, but never present distillation metrics as PPO metrics.
    result = {
        k: payload[k]
        for k in (
            "format",
            "contract",
            "contract_id",
            "architecture",
            "feature_names",
            "deck_counts",
        )
    }
    result.update(
        stage="ppo",
        source_checkpoint_sha256=sha256(checkpoint),
        ppo=report,
        state_dict=state,
        optimizer_state=optimizer.state_dict(),
        total_updates=payload.get("total_updates", 0) + len(reports),
    )
    if head is not None:
        capture.close()
        result["hand_head"] = dict(
            state_dict={k: v.detach().cpu() for k, v in head.state_dict().items()},
            optimizer_state=head_optimizer.state_dict(),
        )
    output.mkdir(parents=True, exist_ok=True)
    torch.save(result, output / "model.pt")
    report["checkpoint_sha256"] = sha256(output / "model.pt")
    (output / "training.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            dict(
                updates=len(reports), parameter_delta_l2=delta, mean_metrics=report["mean_metrics"]
            )
        ),
        flush=True,
    )
    return report
