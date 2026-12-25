// SPDX-License-Identifier: Apache-2.0
#include "managed_round.h"
#include <cstdlib>
#include <iostream>
#include <utility>

namespace nsb = neuralsplice::basalt;
using Id = std::uint32_t;
using Rows = std::vector<std::pair<Id, std::size_t>>;

static void expect(bool pass, const char *message) {
    if (!pass) {
        std::cerr << message << '\n';
        std::exit(1);
    }
}
struct Target {
    Rows rows;
    Id stop = 99;
    bool invalid_result = false;
    Id decode(Id token, std::size_t pos) {
        rows.emplace_back(token, pos);
        return invalid_result ? 100 : (token + 1) % 100;
    }
    bool is_eog(Id id) const { return id == stop; }
};
static void check(const nsb::RoundResult &out, const Target &target,
                  const std::vector<Id> &tokens, const Rows &rows,
                  Id offered, Id accepted, Id stop, std::size_t next_pos) {
    expect(out.tokens == tokens, "wrong verified outputs");
    expect(target.rows == rows, "rejected row ran or target position diverged");
    expect(out.stats.offered == offered && out.stats.accepted == accepted &&
           out.stats.rows == rows.size(), "wrong wire counts");
    expect(out.eog_ordinal == stop && out.next_pos == next_pos, "wrong terminal position");
    expect(out.tokens.size() == out.stats.accepted + 1, "bad LSP1 token/count shape");
    expect(out.stats.commit_us == 0, "serial verification reported a rollback");
}
template <class Fn>
static void invalid(Fn fn, const Target &target) {
    bool threw = false;
    try { fn(); } catch (const std::invalid_argument &) { threw = true; }
    expect(threw && target.rows.empty(), "invalid input mutated the target");
}
int main() {
    const nsb::Request req{10, 3, 50, 60, 100};
    {
        Target t;
        const Id draft[] = {11, 72, 73};
        check(nsb::run_greedy_round(t, req, draft, 3), t, {11, 12},
              {{10, 50}, {11, 51}}, 3, 1, 0, 52);
    }
    {
        Target t;
        const Id draft[] = {20, 21, 22};
        check(nsb::run_greedy_round(t, req, draft, 3), t, {11},
              {{10, 50}}, 3, 0, 0, 51);
    }
    {
        Target t;
        const Id draft[] = {11, 12, 13};
        check(nsb::run_greedy_round(t, req, draft, 3), t, {11, 12, 13, 14},
              {{10, 50}, {11, 51}, {12, 52}, {13, 53}}, 3, 3, 0, 54);
    }
    {
        Target t;
        t.stop = 12;
        const Id draft[] = {11, 12, 13};
        check(nsb::run_greedy_round(t, req, draft, 3), t, {11, 12},
              {{10, 50}, {11, 51}}, 3, 1, 2, 52);
    }
    {
        Target t;
        t.stop = 11;
        const Id draft[] = {11};
        check(nsb::run_greedy_round(t, req, draft, 1), t, {11},
              {{10, 50}}, 1, 0, 1, 51);
    }
    {
        Target t;
        const auto out = nsb::run_greedy_round(t, {10, 0, 59, 60, 100}, nullptr, 0, 17);
        check(out, t, {11}, {{10, 59}}, 0, 0, 0, 60);
        expect(out.stats.draft_us == 17, "worker's draft timing was lost");
    }
    {
        Target t;
        const Id one[] = {11};
        const Id bad[] = {11, 100};
        invalid([&] { nsb::run_greedy_round(t, {10, 1, 59, 60, 100}, one, 1); }, t);
        invalid([&] { nsb::run_greedy_round(t, {10, 0, 60, 60, 100}, nullptr, 0); }, t);
        invalid([&] { nsb::run_greedy_round(t, {100, 1, 2, 60, 100}, one, 1); }, t);
        invalid([&] { nsb::run_greedy_round(t, {10, 0, 50, 60, 100}, one, 1); }, t);
        invalid([&] { nsb::run_greedy_round(t, req, nullptr, 1); }, t);
        invalid([&] { nsb::run_greedy_round(t, req, bad, 2); }, t);
        invalid([&] { nsb::run_greedy_round(t, {10, 65, 0, 200, 100}, one, 65); }, t);
    }
    {
        Target t;
        t.invalid_result = true;
        bool threw = false;
        try { nsb::run_greedy_round(t, req, nullptr, 0); }
        catch (const std::runtime_error &) { threw = true; }
        expect(threw && t.rows.size() == 1, "bad target output must fail the round");
    }

    // Exercise end-to-end greedy parity on a stateful oracle. An accidentally
    // executed rejected row changes the rolling state and every later result.
    struct StatefulTarget {
        Id state = 7;
        std::size_t position = 0;
        Id decode(Id token, std::size_t pos) {
            expect(position++ == pos, "stateful target received a stale position");
            state = (state * 13 + token * 3 + static_cast<Id>(pos) * 7) % 101;
            return state;
        }
        std::vector<Id> states;
        void verify(const std::vector<std::int32_t> &input, std::vector<std::int32_t> &picks, std::size_t pos) {
            expect(pos == position, "batched window starts at stale position");
            StatefulTarget staged;
            staged.state = state;
            staged.position = position;
            states.clear();
            for (std::size_t i = 0; i < input.size(); ++i) {
                picks[i] = static_cast<std::int32_t>(staged.decode(static_cast<Id>(input[i]), pos + i));
                states.push_back(staged.state);
            }
        }
        void keep(int count) {
            expect(count > 0 && static_cast<std::size_t>(count) <= states.size(), "invalid commit prefix");
            position += static_cast<std::size_t>(count);
            state = states[static_cast<std::size_t>(count) - 1];
            states.clear();
        }
        bool is_eog(Id id) const { return id == 100; }
    };
    for (Id first = 0; first < 100; ++first) {
        StatefulTarget baseline, managed, batched;
        Id anchor = first;
        std::size_t pos = 0;
        while (pos < 80) {
            const auto k = std::min<std::size_t>((first + pos) % 8, 79 - pos);
            auto proposal_oracle = managed;
            Id candidate = anchor;
            std::vector<Id> draft;
            for (std::size_t i = 0; i < k; ++i) {
                candidate = proposal_oracle.decode(candidate, pos + i);
                draft.push_back(candidate);
            }
            if (k != 0 && (first + pos) % 3 != 0) {
                const auto mismatch = (first + pos) % k;
                draft[mismatch] = (draft[mismatch] + 1) % 101;
            }
            const auto round = nsb::run_greedy_round(
                managed, {anchor, k, pos, 80, 101}, draft.data(), draft.size());
            const auto batch = nsb::run_batched_round(
                batched, {anchor, k, pos, 80, 101}, draft.data(), draft.size(), 17);
            expect(batch.tokens == round.tokens && batch.next_pos == round.next_pos &&
                   batch.eog_ordinal == round.eog_ordinal && batch.stats.rows == draft.size() + 1 &&
                   batch.stats.accepted == round.stats.accepted && batch.stats.draft_us == 17,
                   "batched and serial window output or counters differ");
            expect(batched.state == managed.state && batched.position == managed.position,
                   "batch commit did not roll back rejected rows");
            for (const Id output : round.tokens) {
                expect(baseline.decode(anchor, pos++) == output,
                       "managed sequence disagreed with stateful greedy baseline");
                anchor = output;
            }
            expect(managed.state == baseline.state && managed.position == pos &&
                   round.next_pos == pos,
                   "managed state does not match the serial committed prefix");
            if (round.eog_ordinal != 0) {
                expect(round.eog_ordinal == round.tokens.size() && baseline.is_eog(anchor),
                       "the verified terminal ID must end the round");
                break;
            }
        }
    }
    using nsb::propose_from_history;
    const std::vector<Id> history{5, 6, 7, 31, 32, 5, 6, 7, 41, 42, 5, 6};
    expect(propose_from_history(history, 7, 2) == std::vector<Id>{41, 42},
           "most recent observed matching suffix should win");
    expect(propose_from_history(history, 7, 1) == std::vector<Id>{41},
           "history exceeded the caller's speculative token budget");
    expect(propose_from_history(history, 7, 3, 2).empty(), "history ignored lookback");
    expect(propose_from_history(history, 4, 3).empty(), "unmatched suffix drafted");
    expect(propose_from_history({}, 4, 3).empty(), "cold history drafted");
    expect(propose_from_history(history, 7, 0).empty(), "K=0 drafted");
    expect(propose_from_history(history, 7, 3, 50, 0).empty(), "zero-width match is invalid");
    expect(propose_from_history(history, 7, 3, 50, 100).empty(), "unbounded match is invalid");
    {
        std::vector<Id> long_history{27, 28, 29};
        long_history.insert(long_history.end(), 200, 22);
        long_history.push_back(27);
        long_history.push_back(28);
        expect(propose_from_history(long_history, 29, 1000).size() == nsb::max_proposals,
               "positive history requests must cap proposal allocation");
    }
    std::cout << "Basalt greedy managed-round CPU tests passed.\n";
}
