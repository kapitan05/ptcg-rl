#pragma once
#include "history.h"
#include "policy.h"

namespace official::mega_lucario {
// Transformer with game memory (token format v3). The arena creates one agent per game and
// seat, so the memory always starts empty.
class TransformerHistoryPolicy final : public TransformerPolicy {
    lucario_history::History history;
protected:
    lucario_tokens::Matrix encode(const Observation& obs) const override {
        return lucario_history::tokenize(obs,{},table,history);
    }
public:
    using TransformerPolicy::TransformerPolicy;
    std::vector<int> decide(const Observation& obs) override {
        // Every decision counts, including forced ones that skip the model. Writing a
        // training record only reads the memory.
        history.update(obs,table);
        return TransformerPolicy::decide(obs);
    }
};
} // namespace official::mega_lucario
