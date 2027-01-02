#pragma once
#include <cstdint>
#include <ostream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

// Binary PPO rollout records ("ptcg-ppo-bin-v1", little-endian, packed): the learner's
// decisions with Transformer tokens and behavior statistics, read by ppo/binrollout.py.
// File: "PPOB" u32 version u32 width u64 seed u32 games, then per seat: u8 sampled,
// f64 temperature, u32 sample_seed, str agent, str model_id (str = u16 length + bytes).
// Records: u8 'D' u32 game u8 seat u32 step f64 logp f64 value f64 entropy u16 queries,
//          per query u16 tokens i16 target_token f32[tokens*width];
//          u8 'H' u32 game u8 seat u32 step u8 cards i32[cards] card ids: the acting player's
//          own hand at every decision of both seats (only with --rollout-hands 1);
//          u8 'T' u32 game i8 result u32 steps u16 agent_errors u16 engine_errors.
namespace rollout_bin {
constexpr std::uint32_t VERSION = 1;
template<class T> inline void put(std::ostream& out, T value) {
    static_assert(std::is_arithmetic_v<T>);
    out.write(reinterpret_cast<const char*>(&value), sizeof(T));
}
inline void put_string(std::ostream& out, const std::string& value) {
    if (value.size() > UINT16_MAX) throw std::runtime_error("Rollout string too long");
    put<std::uint16_t>(out, static_cast<std::uint16_t>(value.size()));
    out.write(value.data(), static_cast<std::streamsize>(value.size()));
}
inline void put_floats(std::ostream& out, const std::vector<std::vector<double>>& rows, std::size_t width) {
    std::vector<float> buffer;
    buffer.reserve(rows.size() * width);
    for (const auto& row : rows) {
        if (row.size() != width) throw std::runtime_error("Rollout token width mismatch");
        for (double value : row) buffer.push_back(static_cast<float>(value));
    }
    out.write(reinterpret_cast<const char*>(buffer.data()),
              static_cast<std::streamsize>(buffer.size() * sizeof(float)));
}
}  // namespace rollout_bin
