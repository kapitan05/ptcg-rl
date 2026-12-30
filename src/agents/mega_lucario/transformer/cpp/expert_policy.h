#pragma once

#include <array>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "policy.h"

namespace official::mega_lucario {

// Exclusive card IDs per official deck (verified against src/agents/*/deck.csv by unit tests).
// Every Pokemon and basic Energy in the four official decks is exclusive, enabling turn-1
// opponent deck identification purely from strictly public zones (active, bench, discard).
inline const std::array<std::pair<std::string, std::set<int>>, 4>& deck_signatures() {
    static const std::array<std::pair<std::string, std::set<int>>, 4> sigs = {{
        {"mega_lucario", {6, 673, 674, 675, 676, 677, 678, 1102, 1123, 1141, 1142, 1159, 1252}},
        {"dragapult", {2, 5, 119, 120, 121, 140, 184, 235, 1071, 1079, 1080, 1120, 1156, 1198, 1210, 1256}},
        {"iono", {4, 265, 268, 269, 270, 271, 1110, 1118, 1233, 1254}},
        {"mega_abomasnow", {3, 721, 722, 723, 1126, 1262}},
    }};
    return sigs;
}

inline std::string detect_opponent_deck(const Observation& obs) {
    const int opp = 1 - obs.current.yourIndex;
    const auto& ps = obs.current.players.at(opp);
    std::vector<int> ids;
    auto collect_card = [&](const CardView& c) {
        if (!c.present) return;
        ids.push_back(c.id);
        for (const auto& e : c.energyCards) if (e.present) ids.push_back(e.id);
        for (const auto& t : c.tools) if (t.present) ids.push_back(t.id);
        for (const auto& p : c.preEvolution) if (p.present) ids.push_back(p.id);
    };
    for (const auto& c : ps.active) collect_card(c);
    for (const auto& c : ps.bench) collect_card(c);
    for (const auto& c : ps.discard) if (c.present) ids.push_back(c.id);

    std::string best;
    int best_count = 0;
    bool tie = false;
    for (const auto& [name, cards] : deck_signatures()) {
        int count = 0;
        for (int id : ids) if (cards.count(id)) ++count;
        if (count > best_count) {
            best = name;
            best_count = count;
            tie = false;
        } else if (count > 0 && count == best_count) {
            tie = true;
        }
    }
    return (best_count > 0 && !tie) ? best : "";
}

struct ExpertConfig {
    std::string default_model;
    std::map<std::string, std::string> experts;
};

inline ExpertConfig load_expert_config(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("Cannot open expert config: " + path);
    const auto base = std::filesystem::path(path).parent_path();
    static const std::set<std::string> valid_decks = {
        "mega_lucario", "dragapult", "iono", "mega_abomasnow"
    };
    ExpertConfig cfg;
    std::string line;
    auto trim = [](std::string s) {
        const auto start = s.find_first_not_of(" \t\r\n");
        if (start == std::string::npos) return std::string{};
        const auto end = s.find_last_not_of(" \t\r\n");
        return s.substr(start, end - start + 1);
    };
    while (std::getline(in, line)) {
        line = trim(line);
        if (line.empty() || line[0] == '#') continue;
        const auto eq = line.find('=');
        if (eq == std::string::npos) throw std::runtime_error("Invalid expert config line: " + line);
        const std::string key = trim(line.substr(0, eq));
        std::filesystem::path target = trim(line.substr(eq + 1));
        if (target.empty()) throw std::runtime_error("Empty model path in expert config: " + key);
        if (target.is_relative() && !base.empty()) target = base / target;
        if (key == "default") {
            cfg.default_model = target.string();
        } else if (valid_decks.count(key)) {
            cfg.experts[key] = target.string();
        } else {
            throw std::runtime_error("Unknown deck key in expert config: " + key);
        }
    }
    if (cfg.default_model.empty()) throw std::runtime_error("Expert config missing default=...: " + path);
    return cfg;
}

class ExpertPolicy final : public Agent {
    std::unique_ptr<TransformerPolicy> default_policy;
    std::map<std::string, std::unique_ptr<TransformerPolicy>> experts;
    std::string locked_deck;
    TransformerPolicy* last_active = nullptr;

    TransformerPolicy& select(const Observation& obs) {
        if (locked_deck.empty()) locked_deck = detect_opponent_deck(obs);
        if (!locked_deck.empty()) {
            auto it = experts.find(locked_deck);
            if (it != experts.end()) return *it->second;
        }
        return *default_policy;
    }

public:
    ExpertPolicy(const CardTableView& table, const std::vector<int>& deck,
                 std::shared_ptr<const transformer::Model> default_model,
                 const std::map<std::string, std::shared_ptr<const transformer::Model>>& expert_models)
        : default_policy(std::make_unique<TransformerPolicy>(table, deck, std::move(default_model))) {
        for (const auto& [name, model] : expert_models) {
            experts.emplace(name, std::make_unique<TransformerPolicy>(table, deck, model));
        }
    }

    std::vector<int> decide(const Observation& obs) override {
        auto& active = select(obs);
        last_active = &active;
        return active.decide(obs);
    }

    void write_training_record(std::ostream& out, const Observation& obs,
                               const std::vector<int>& action) const override {
        if (!last_active) throw std::runtime_error("Missing ExpertPolicy decision record");
        last_active->write_training_record(out, obs, action);
    }
};

}  // namespace official::mega_lucario
