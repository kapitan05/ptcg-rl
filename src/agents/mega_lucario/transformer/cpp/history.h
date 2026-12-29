#pragma once
#include <set>
#include "features.h"

// C++ twin of ../history.py and ../history_features.py. Both must give identical numbers at
// every decision: change them together and check with ../scripts/history_parity.py.
namespace lucario_history {
using namespace official;
constexpr int LOG_TURN_START=2,LOG_OPPONENT_DRAW=5,LOG_ATTACK=15;
constexpr int HAND=2;  // area code in card-move events
constexpr int GLOBAL_START=82,BOARD_COLUMN=23;
using Serials=std::set<int>;

// Number of the opponent's latest turn (running or finished); 0 if there was none.
inline int opponent_turn(const CurrentView& cur){
    if(cur.turn<=0)return 0;
    const bool mine=(cur.turn%2==1)==(cur.firstPlayer==cur.yourIndex);
    return mine ? cur.turn-1 : cur.turn;
}
// Six Board slots of one player: active first, then the bench; empty slots are not present.
inline std::vector<CardView> board(const PlayerView& player){
    std::vector<CardView> cards{player.active.empty() ? CardView{} : player.active[0]};
    return concat(cards,player.bench);
}
// Serials of a Pokemon and the cards under it: evolving changes the top serial.
inline Serials lineage(const CardView& card){
    Serials result{card.serial};
    for(const auto& c:card.preEvolution)if(c.present)result.insert(c.serial);
    return result;
}
inline bool overlap(const Serials& a,const Serials& b){
    return std::any_of(a.begin(),a.end(),[&](int serial){return b.count(serial)>0;});
}
inline Serials serials_of(const std::vector<CardView>& cards){
    Serials result;
    for(const auto& c:cards)if(c.present)result.insert(c.serial);
    return result;
}
// Change of the opponent's hand after my last decision but before their turn started.
inline int hand_change_before_turn(const Observation& obs){
    int change=0;
    for(const auto& log:obs.logs){
        if(log.type==LOG_TURN_START)break;
        if(log.type==LOG_OPPONENT_DRAW)++change;
        else if(log.playerIndex==1-obs.current.yourIndex)change+=(log.toArea==HAND)-(log.fromArea==HAND);
    }
    return change;
}

// Counters for one seat in one game. Call update() exactly once per decision.
class History {
    struct Pokemon {Serials serials;int hp,damage;};
    struct Hit {Serials serials;int damage;};
    bool seen=false,was_opponent_turn=false;
    int latest_opponent_turn=0,opponent_hand=0,my_prizes_left=0,opponent_prizes_left=0,my_prizes_pending=0;
    std::vector<Pokemon> pokemon;  // mine, at the previous decision
    std::vector<Hit> hits;         // in the opponent's latest turn
    Serials opponent_discard;
    int turn_damage=0,game_damage=0,attacked=0,game_attacks=0;
    int opponent_prizes_taken=0,my_prizes_taken=0,hand_change=0;
    std::array<int,4> discarded{};  // item, supporter, energy, pokemon

    void count(int damage){turn_damage+=damage;game_damage+=damage;}
    static int damage_on(const CardView& card){return std::max(0,card.maxHp-card.hp);}
    // A knocked-out Pokemon counts with the HP it had left.
    void add_damage(const PlayerView& me,const Serials& alive){
        for(const auto& card:board(me)){
            if(!card.present)continue;
            const auto serials=lineage(card);
            int before=0;
            for(const auto& old:pokemon)if(overlap(old.serials,serials))before+=old.damage;
            const int damage=std::max(0,damage_on(card)-before);
            if(damage){hits.push_back({serials,damage});count(damage);}
        }
        const auto discard=serials_of(me.discard);
        for(const auto& old:pokemon)
            if(!overlap(old.serials,alive) && overlap(old.serials,discard))count(old.hp);
    }
public:
    void update(const Observation& obs,const CardTableView& table){
        const auto& cur=obs.current;
        const auto& me=cur.players[cur.yourIndex];const auto& opponent=cur.players[1-cur.yourIndex];
        const int latest=opponent_turn(cur);
        const bool new_turn=latest!=latest_opponent_turn;
        if(new_turn){
            turn_damage=attacked=hand_change=opponent_prizes_taken=0;
            hits.clear();discarded.fill(0);
        }
        // Taking a prize shrinks your own pile; dealing prizes at setup grows it.
        const int my_prizes=count_of(me.prize),opponent_prizes=count_of(opponent.prize);
        (was_opponent_turn ? my_prizes_taken : my_prizes_pending)+=std::max(0,my_prizes_left-my_prizes);
        if(new_turn){my_prizes_taken=my_prizes_pending;my_prizes_pending=0;}
        for(const auto& log:obs.logs)
            if(log.type==LOG_ATTACK && log.playerIndex!=cur.yourIndex){++game_attacks;attacked=1;}
        // A Pokemon that left play and is played again later starts without its old hits.
        Serials alive;
        for(const auto& card:board(me))if(card.present)alive.merge(lineage(card));
        std::erase_if(hits,[&](const Hit& hit){return !overlap(hit.serials,alive);});
        // Changes made during my own turn are not the opponent's doing.
        if(seen && (new_turn || was_opponent_turn)){
            add_damage(me,alive);
            hand_change+=opponent.handCount-opponent_hand;
            if(new_turn)hand_change-=hand_change_before_turn(obs);
            opponent_prizes_taken+=std::max(0,opponent_prizes_left-opponent_prizes);
            for(const auto& card:opponent.discard){
                if(!card.present || opponent_discard.count(card.serial))continue;
                const int type=table.at(card.id).cardType;
                discarded[0]+=type==1;discarded[1]+=type==3;
                discarded[2]+=type==5 || type==6;discarded[3]+=type==0;
            }
        }
        pokemon.clear();
        for(const auto& card:board(me))if(card.present)pokemon.push_back({lineage(card),card.hp,damage_on(card)});
        opponent_discard=serials_of(opponent.discard);
        opponent_hand=opponent.handCount;
        my_prizes_left=my_prizes;opponent_prizes_left=opponent_prizes;
        latest_opponent_turn=latest;
        was_opponent_turn=cur.turn>0 && cur.turn==latest;
        seen=true;
    }
    // Raw numbers for the Global row, in the order of history.NAMES.
    std::vector<int> values() const {
        return {turn_damage,game_damage,attacked,game_attacks,opponent_prizes_taken,my_prizes_taken,
                hand_change,discarded[0],discarded[1],discarded[2],discarded[3]};
    }
    // Damage taken in the opponent's latest turn, for each of my Board rows.
    std::vector<int> board_damage(const Observation& obs) const {
        std::vector<int> result;
        for(const auto& card:board(obs.current.players[obs.current.yourIndex])){
            int damage=0;
            if(card.present)for(const auto& hit:hits)if(overlap(hit.serials,lineage(card)))damage+=hit.damage;
            result.push_back(damage);
        }
        return result;
    }
};
// Token format v3: v2 tokens plus the memory; `history` must already include this decision.
inline lucario_tokens::Matrix tokenize(const Observation& obs,const std::vector<int>& prefix,
                                       const CardTableView& table,const History& history){
    auto squash=[](float v){return std::copysign(std::log1p(std::abs(v)),v);};
    auto x=lucario_tokens::tokenize(obs,prefix,table);
    const auto values=history.values(),damage=history.board_damage(obs);
    for(std::size_t i=0;i<values.size();++i)x[0][GLOBAL_START+i]=squash(values[i]);
    for(std::size_t i=0;i<damage.size();++i)x[1+i][BOARD_COLUMN]=squash(damage[i]);
    return x;
}
} // namespace lucario_history
