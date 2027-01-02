#pragma once
#include "policy.h"
#include "../gbdt/cpp/policy.h"
#include "../transformer/cpp/expert_policy.h"
#include "../transformer/cpp/history_policy.h"
#include "training_trace.h"

namespace official::mega_lucario {
// All Lucario model assets and training-record details stay with the agent.
class RecordedPolicy final : public Agent {
    std::unique_ptr<Agent> inner;
    const CardTableView& table;
    std::shared_ptr<const gbdt::Model> trees;
    std::shared_ptr<const transformer::Model> neural;
public:
    RecordedPolicy(std::unique_ptr<Agent> inner, const CardTableView& table,
                   std::shared_ptr<const gbdt::Model> trees,
                   std::shared_ptr<const transformer::Model> neural)
        : inner(std::move(inner)),table(table),trees(std::move(trees)),neural(std::move(neural)) {}
    std::vector<int> decide(const Observation& obs) override { return inner->decide(obs); }
    void write_training_record(std::ostream& out,const Observation& obs,const std::vector<int>& action) const override {
        if(neural){inner->write_training_record(out,obs,action);return;}
        out << ",\"gbdt_queries\":";
        lucario_trace::gbdt_queries(out,obs,action,table,trees.get());
    }
    void write_rollout_record(std::ostream& out,const Observation& obs,const std::vector<int>& action,int game,int seat,int step) const override {
        if(!neural)throw std::runtime_error("Binary rollout records require a Transformer");
        inner->write_rollout_record(out,obs,action,game,seat,step);
    }
};
inline AgentFactory factory(const std::string& name,const CardTableView& table,
                            const std::vector<int>& deck,const std::string& path) {
    lucario_features::check_deck(deck);
    std::map<int,int> counts;
    for(int id:deck)++counts[id];
    std::shared_ptr<const gbdt::Model> trees;
    std::shared_ptr<const transformer::Model> neural;
    std::map<std::string, std::shared_ptr<const transformer::Model>> expert_models;
    bool is_expert = false;
    if(name=="mega_lucario_gbdt")
        trees=std::make_shared<gbdt::Model>(path,lucario_schema::ID,lucario_schema::NAMES,counts);
    else if(name=="mega_lucario_transformer")
        neural=std::make_shared<transformer::Model>(path,lucario_schema::TRANSFORMER_ID,lucario_schema::ID,198,counts);
    else if(name=="mega_lucario_transformer_h")
        neural=std::make_shared<transformer::Model>(path,lucario_schema::TRANSFORMER_H_ID,lucario_schema::ID,198,counts);
    else if(name=="mega_lucario_expert") {
        is_expert = true;
        const auto cfg = load_expert_config(path);
        neural = std::make_shared<transformer::Model>(cfg.default_model,lucario_schema::TRANSFORMER_ID,lucario_schema::ID,198,counts);
        for (const auto& [deck_name, model_path] : cfg.experts) {
            expert_models.emplace(deck_name, std::make_shared<transformer::Model>(
                model_path, lucario_schema::TRANSFORMER_ID, lucario_schema::ID, 198, counts));
        }
    }
    else if(name!="mega_lucario" || !path.empty())throw std::runtime_error("Invalid Lucario policy/model");
    AgentFactory result;
    result.schema_id=lucario_schema::ID;
    result.model_id=trees?trees->id:neural?neural->id:"";
    result.supports_sampling=!is_expert && neural && neural->has_value();
    result.supports_rollout_bin=result.supports_sampling;
    result.create=[name,&table,deck,trees,neural,expert_models,is_expert](SamplingOptions sampling)->std::unique_ptr<Agent> {
        if(sampling.enabled && (is_expert || !neural || !neural->has_value()))throw std::runtime_error("Sampling requires Transformer with Value");
        std::unique_ptr<Agent> inner;
        if(trees)inner=std::make_unique<GbdtPolicy>(table,deck,trees);
        else if(is_expert)inner=std::make_unique<ExpertPolicy>(table,deck,neural,expert_models);
        else if(neural){
            const ppo::Sampling config{sampling.enabled,sampling.seed,sampling.temperature};
            if(name=="mega_lucario_transformer_h")inner=std::make_unique<TransformerHistoryPolicy>(table,deck,neural,config);
            else inner=std::make_unique<TransformerPolicy>(table,deck,neural,config);
        }
        else inner=std::make_unique<Policy>(table,deck);
        return std::make_unique<RecordedPolicy>(std::move(inner),table,trees,neural);
    };
    return result;
}
}
