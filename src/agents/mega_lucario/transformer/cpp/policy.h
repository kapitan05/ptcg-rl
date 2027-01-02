#pragma once
#include <memory>
#include "features.h"
#include "model.h"
#include "../../cpp/json_numbers.h"
#include "../../../cpp/rollout_bin.h"
#include "../../ppo/cpp/sampling.h"

namespace official::mega_lucario {
class TransformerPolicy : public Agent {
protected:
    const CardTableView& table;
    // Token format of this agent; history_policy.h overrides it.
    virtual lucario_tokens::Matrix encode(const Observation& obs) const {return lucario_tokens::tokenize(obs,{},table);}
private:
    std::shared_ptr<const transformer::Model> model;
    ppo::Sampling sampling;
    std::mt19937 rng;
    struct Query {std::vector<int> prefix,options;std::vector<double> scores;int target;double value;};
    lucario_tokens::Matrix last_tokens;
    std::vector<Query> last_queries;
    std::vector<int> last_action;
    bool recorded=false;
    mutable bool has_encoding=false;
    mutable transformer::Model::Prepared prepared;
public:
    ppo::Statistics last;
    TransformerPolicy(const CardTableView& table,const std::vector<int>& deck,std::shared_ptr<const transformer::Model> model, ppo::Sampling sampling={})
        :table(table),model(std::move(model)),sampling(sampling),rng(sampling.seed) {
        lucario_features::check_deck(deck);
        if(!this->model)throw std::runtime_error("mega_lucario_transformer requires a model");
        if(sampling.enabled && !this->model->has_value())throw std::runtime_error("PPO sampling requires a Value head");
    }
    std::vector<int> decide(const Observation& obs) override {
        last={};last_queries.clear();recorded=false;
        last_tokens.clear();
        bool encoded=false;
        std::vector<int> action;
        while(count_of(action)<obs.select.maxCount){
            const auto options=lucario_features::options_for(obs,action);
            if(options.empty())throw std::runtime_error("No legal Transformer candidate");
            std::vector<double> scores;
            std::size_t chosen=0;double value=0;
            // A unique legal action needs no Policy evaluation. If a replay is
            // requested, its scores/Value are computed by the record hook.
            // Stochastic rollouts still evaluate Value and consume the same RNG.
            if(options.size()>1 || sampling.enabled){
                if(last_tokens.empty()){
                    last_tokens=encode(obs);
                    model->prepare(last_tokens,prepared);encoded=true;
                }
                lucario_tokens::set_prefix(last_tokens,obs,action);
                auto output=model->evaluate(prepared,last_tokens);value=output.value;
                for(int index:lucario_tokens::indices(obs,options))scores.push_back(output.scores[index]);
                last.value=value;
                const double maximum=*std::max_element(scores.begin(),scores.end());
                while(scores[chosen]<maximum-lucario_schema::TRANSFORMER_TIE)++chosen;
            }
            if(sampling.enabled)chosen=ppo::sample(scores,sampling.temperature,rng,last);
            else ++last.queries;
            int best=options[chosen];
            last_queries.push_back({action,options,std::move(scores),best,value});
            if(best==-1)break;
            action.push_back(best);
        }
        last_action=action;
        recorded=true;
        has_encoding=encoded;
        return action;
    }
    void write_training_record(std::ostream& out,const Observation& obs,const std::vector<int>& action) const override {
        if(!recorded || action!=last_action)throw std::runtime_error("Missing Transformer decision record");
        auto rows=last_tokens.empty() ? encode(obs) : last_tokens;
        std::string buffer;buffer.reserve(rows.size()*198*8);
        buffer+=",\"transformer_queries\":[";
        for(std::size_t q=0;q<last_queries.size();++q){const auto& query=last_queries[q];
            if(q)buffer+=',';
            lucario_tokens::set_prefix(rows,obs,query.prefix);
            buffer+="{\"prefix\":";lucario_json::numbers(buffer,query.prefix);
            buffer+=",\"options\":";lucario_json::numbers(buffer,query.options);
            buffer+=",\"target\":";lucario_json::number(buffer,query.target);
            buffer+=",\"features\":[";
            for(std::size_t i=0;i<rows.size();++i){if(i)buffer+=',';lucario_json::numbers(buffer,rows[i]);}
            auto scores=query.scores;double value=query.value;
            if(scores.empty()){
                if(!has_encoding){model->prepare(rows,prepared);has_encoding=true;}
                auto output=model->evaluate(prepared,rows);value=output.value;
                for(int index:lucario_tokens::indices(obs,query.options))scores.push_back(output.scores[index]);
            }
            buffer+="],\"scores\":";lucario_json::numbers(buffer,scores);
            buffer+=",\"value\":";lucario_json::number(buffer,value);buffer+='}';
        }
        buffer+=']';
        if(sampling.enabled){
            buffer+=",\"ppo\":{\"old_logp\":";lucario_json::number(buffer,last.logp);
            buffer+=",\"old_value\":";lucario_json::number(buffer,last.value);
            buffer+=",\"old_entropy\":";lucario_json::number(buffer,last.entropy);
            buffer+=",\"queries\":";lucario_json::number(buffer,last.queries);buffer+='}';
        }
        out.write(buffer.data(),buffer.size());
    }
    void write_rollout_record(std::ostream& out,const Observation& obs,const std::vector<int>& action,int game,int seat,int step) const override {
        if(!recorded || action!=last_action)throw std::runtime_error("Missing Transformer decision record");
        if(!sampling.enabled || last.queries!=count_of(last_queries))throw std::runtime_error("Rollout records require sampled statistics");
        if(last_queries.size()>UINT16_MAX)throw std::runtime_error("Too many rollout queries");
        rollout_bin::put<std::uint8_t>(out,'D');
        rollout_bin::put<std::uint32_t>(out,game);rollout_bin::put<std::uint8_t>(out,seat);rollout_bin::put<std::uint32_t>(out,step);
        rollout_bin::put<double>(out,last.logp);rollout_bin::put<double>(out,last.value);rollout_bin::put<double>(out,last.entropy);
        rollout_bin::put<std::uint16_t>(out,static_cast<std::uint16_t>(last_queries.size()));
        if(last_queries.empty())return;
        auto rows=last_tokens;
        for(const auto& query:last_queries){
            lucario_tokens::set_prefix(rows,obs,query.prefix);
            rollout_bin::put<std::uint16_t>(out,static_cast<std::uint16_t>(rows.size()));
            rollout_bin::put<std::int16_t>(out,static_cast<std::int16_t>(lucario_tokens::indices(obs,{query.target})[0]));
            rollout_bin::put_floats(out,rows,198);
        }
    }
};
} // namespace official::mega_lucario
