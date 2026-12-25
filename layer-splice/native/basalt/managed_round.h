// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace neuralsplice::basalt {

inline constexpr std::size_t max_proposals = 64;
inline constexpr std::size_t max_history_lookback = 4096;
inline constexpr std::size_t max_history_match = 16;

struct Request {
    std::uint32_t anchor;
    std::size_t k, pos, ctx;
    std::uint32_t vocab;
};

// Field order is the LSP1 MANAGED counts record. Publish these six values
// individually as u32s; do not serialize native object storage.
struct RoundStats {
    std::uint32_t offered = 0, accepted = 0, rows = 0;
    std::uint32_t draft_us = 0, verify_us = 0, commit_us = 0;
};

struct RoundResult {
    std::vector<std::uint32_t> tokens;
    std::size_t next_pos = 0;
    std::uint32_t eog_ordinal = 0;
    RoundStats stats;
};

inline void validate_round(const Request &req, const std::uint32_t *proposals, std::size_t offered) {
    if (req.vocab == 0 || req.anchor >= req.vocab || req.pos >= req.ctx ||
        req.k >= req.ctx - req.pos || offered > req.k ||
        offered > max_proposals || (offered != 0 && proposals == nullptr)) {
        throw std::invalid_argument("invalid Basalt managed request");
    }
    for (std::size_t i = 0; i < offered; ++i) {
        if (proposals[i] >= req.vocab) {
            throw std::invalid_argument("Basalt draft token outside vocabulary");
        }
    }

}

inline std::uint32_t elapsed_us(std::chrono::steady_clock::time_point start) {
    using Micros = std::chrono::microseconds;
    const auto elapsed = std::chrono::duration_cast<Micros>(std::chrono::steady_clock::now() - start).count();
    return static_cast<std::uint32_t>(std::min<Micros::rep>(elapsed, std::numeric_limits<std::uint32_t>::max()));
}

// Verify all candidate rows in one native window, then keep only the anchor
// and its matching, non-stop prefix. The final prediction is not yet in KV.
template <class Backend>
RoundResult run_batched_round(Backend &target, const Request &req,
                              const std::uint32_t *proposals, std::size_t offered, std::uint32_t draft_us) {
    validate_round(req, proposals, offered);
    std::vector<std::int32_t> input, picks(offered + 1, -1);
    input.reserve(offered + 1);
    input.push_back(static_cast<std::int32_t>(req.anchor));
    for (std::size_t i = 0; i < offered; ++i) input.push_back(static_cast<std::int32_t>(proposals[i]));

    RoundResult out;
    out.stats.offered = static_cast<std::uint32_t>(offered);
    out.stats.rows = static_cast<std::uint32_t>(input.size());
    out.stats.draft_us = draft_us;
    const auto start = std::chrono::steady_clock::now();
    target.verify(input, picks, req.pos);
    for (std::size_t i = 0; i < picks.size(); ++i) {
        if (picks[i] < 0 || static_cast<std::uint32_t>(picks[i]) >= req.vocab)
            throw std::runtime_error("Basalt target token outside vocabulary");
        const auto pick = static_cast<std::uint32_t>(picks[i]);
        out.tokens.push_back(pick);
        if (target.is_eog(pick)) {
            out.eog_ordinal = static_cast<std::uint32_t>(out.tokens.size());
            break;
        }
        if (i == offered || pick != proposals[i]) break;
        ++out.stats.accepted;
    }
    out.stats.verify_us = elapsed_us(start);
    const auto commit_start = std::chrono::steady_clock::now();
    target.keep(static_cast<int>(out.tokens.size()));
    out.stats.commit_us = elapsed_us(commit_start);
    out.next_pos = req.pos + out.tokens.size();
    return out;
}

// Greedy only: Backend::decode(token,pos) commits exactly one input row and
// returns the native target's greedy next ID, not a sampled or draft ID.
// Backend::is_eog(id) identifies stop IDs (the worker can disable this in
// ignore-EOS mode). The call starts with valid target state through pos-1.
// On any error thrown after the first decode, the caller must discard/reset
// the session rather than continue with an unknown partially mutated state.
template <class Backend>
RoundResult run_greedy_round(Backend &target, const Request &req,
                            const std::uint32_t *proposals, std::size_t offered,
                            std::uint32_t draft_us = 0) {
    validate_round(req, proposals, offered);

    RoundResult out;
    out.tokens.reserve(offered + 1);
    out.next_pos = req.pos;
    out.stats.offered = static_cast<std::uint32_t>(offered);
    out.stats.draft_us = draft_us;
    auto row = req.anchor;
    const auto start = std::chrono::steady_clock::now();

    for (std::size_t i = 0; i <= offered; ++i) {
        const auto next = target.decode(row, out.next_pos);
        if (next >= req.vocab) {
            throw std::runtime_error("Basalt target token outside vocabulary");
        }
        ++out.next_pos;
        ++out.stats.rows;
        out.tokens.push_back(next);
        if (target.is_eog(next)) {
            out.eog_ordinal = static_cast<std::uint32_t>(out.tokens.size());
            break;
        }
        if (i == offered || next != proposals[i]) {
            break;
        }
        ++out.stats.accepted;
        row = next;
    }

    // A mismatch/EOG is never decoded as an extra row: the final token is
    // the next anchor, already verified but not yet in the target state.
    // Consequently no rollback or commit-time copy is performed here.
    using Micros = std::chrono::microseconds;
    const auto elapsed = std::chrono::duration_cast<Micros>(
        std::chrono::steady_clock::now() - start).count();
    out.stats.verify_us = static_cast<std::uint32_t>(
        std::min<Micros::rep>(elapsed, std::numeric_limits<std::uint32_t>::max()));
    return out;
}

// Reuse only an observed continuation of the most recent matching suffix
// in the committed history. 'anchor' is not part of that history yet.
// No prediction, user input, or guessed state can become a target output
// except by exact comparison inside run_greedy_round above.
inline std::vector<std::uint32_t> propose_from_history(
    const std::vector<std::uint32_t> &history, std::uint32_t anchor,
    std::size_t k, std::size_t lookback = max_history_lookback,
    std::size_t width = 3) {
    const auto n = history.size();
    if (k == 0 || lookback == 0 || width == 0 || width > max_history_match ||
        n < 2 || width > n) {
        return {};
    }
    const auto scan = std::min({lookback, max_history_lookback, n - 1});
    const auto budget = std::min(k, max_proposals);
    for (std::size_t offset = 0; offset < scan; ++offset) {
        const auto end = n - 2 - offset;
        if (end + 1 < width || history[end] != anchor) {
            continue;
        }
        bool equal = true;
        for (std::size_t delta = 1; delta < width; ++delta) {
            if (history[end - delta] != history[n - delta]) {
                equal = false;
                break;
            }
        }
        if (equal) {
            const auto start = end + 1;
            const auto count = std::min(budget, n - start);
            using Difference = std::vector<std::uint32_t>::difference_type;
            return {history.begin() + static_cast<Difference>(start),
                    history.begin() + static_cast<Difference>(start + count)};
        }
    }
    return {};
}

} // namespace neuralsplice::basalt
