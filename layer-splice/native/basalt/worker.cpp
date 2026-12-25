// SPDX-License-Identifier: Apache-2.0
#include "basalt/model/adapter.hpp"
#include "managed_round.h"
#include "lsp1.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Session = basalt::model::ModelSession;
using Factory = std::function<std::unique_ptr<Session>()>;
namespace greedy = neuralsplice::basalt;

std::string from_env(const char * name, bool required = true) {
    const char * value = std::getenv(name);
    if ((!value || !*value) && required) throw std::runtime_error(std::string("missing ") + name);
    return value ? value : "";
}

bool component(const std::string & value) {
    return !value.empty() && value.size() <= 64 &&
        std::all_of(value.begin(), value.end(), [](unsigned char ch) {
            return (ch >= '0' && ch <= '9') || (ch >= 'A' && ch <= 'Z') ||
                   (ch >= 'a' && ch <= 'z') || ch == '_' || ch == '-';
        });
}

using Channel = std::unique_ptr<lsp1_channel, decltype(&lsp1_channel_close)>;
Channel open_channel(const std::string & session, const std::string & channel) {
    if (!component(session) || !component(channel)) throw std::runtime_error("invalid mailbox name");
    char path[LSP1_PATH_MAX]{};
    if (!lsp1_channel_path(path, session.c_str(), channel.c_str())) throw std::runtime_error("mailbox path too long");
    Channel result(lsp1_channel_open(path, false, 60.0), lsp1_channel_close);
    if (!result || lsp1_channel_dtype(result.get()) != LSP1_DTYPE_U32)
        throw std::runtime_error("mailbox missing or not u32");
    return result;
}

void ready_file() {
    const auto ready = from_env("NEURALSPLICE_LSP1_READY_FILE", false);
    if (ready.empty()) return;
    auto tmp = std::filesystem::path(ready);
    tmp += ".basalt-tmp";
    if (std::filesystem::exists(tmp) || std::filesystem::exists(ready))
        throw std::runtime_error("readiness path must be new");
    std::ofstream f(tmp, std::ios::binary);
    if (!(f << "ready\n")) throw std::runtime_error("cannot write readiness marker");
    f.close();
    if (!f) throw std::runtime_error("cannot close readiness marker");
    std::filesystem::rename(tmp, ready);
}

struct Backend {
    Session & session;
    const std::vector<int32_t> & stop_ids;
    uint32_t vocab;

    uint32_t decode(uint32_t token, size_t position) {
        if (token >= vocab) throw std::runtime_error("token outside vocabulary");
        const int32_t input = static_cast<int32_t>(token);
        int32_t next = -1;
        basalt::model::DecodeRequest req{};
        req.tokens = &input;
        req.n_tokens = 1;
        req.pos = static_cast<int64_t>(position);
        req.next_token = &next;
        const auto status = session.decode_window(req);
        if (!status.ok()) throw std::runtime_error("Basalt decode refused: " + status.message);
        if (next < 0 || static_cast<uint32_t>(next) >= vocab) throw std::runtime_error("Basalt returned invalid token");
        keep(1);
        return static_cast<uint32_t>(next);
    }

    void verify(const std::vector<int32_t> &input, std::vector<int32_t> &picks, size_t position) {
        basalt::model::DecodeRequest req{};
        req.tokens = input.data();
        req.n_tokens = static_cast<int>(input.size());
        req.pos = static_cast<int64_t>(position);
        req.row_tokens = picks.data();
        const auto status = session.decode_window(req);
        if (!status.ok()) throw std::runtime_error("Basalt batched decode refused: " + status.message);
    }

    void keep(int count) {
        Session * slots[] = {&session};
        const int kept[] = {count};
        const auto commit = session.decode_kept(slots, kept, 1);
        if (!commit.ok()) throw std::runtime_error("Basalt commit refused: " + commit.message);
    }

    bool is_eog(uint32_t id) const {
        return std::find(stop_ids.begin(), stop_ids.end(), static_cast<int32_t>(id)) != stop_ids.end();
    }
};

void send(lsp1_channel * out, const uint32_t * values, size_t n, uint32_t flags, bool end) {
    const uint32_t shape[]{1, static_cast<uint32_t>(n), 1};
    if (!lsp1_produce_timeout(out, values, n * sizeof(uint32_t), shape, flags, end, 30.0))
        throw std::runtime_error("mailbox reply timed out");
}
} // namespace

// Defined in the out-of-tree source linked by the opt-in Basalt build.
int neuralsplice_basalt_worker(Factory make_session, int n_vocab, int64_t max_context,
                               const std::vector<int32_t> & stop_ids) {
    try {
        if (n_vocab <= 0 || max_context < 1 || max_context > INT32_MAX || stop_ids.empty() ||
            std::any_of(stop_ids.begin(), stop_ids.end(), [=](auto id) { return id < 0 || id >= n_vocab; }))
            throw std::runtime_error("invalid vocabulary, context, or EOG configuration");

        const auto sid = from_env("NEURALSPLICE_LSP1_SESSION");
        const auto in_name = from_env("NEURALSPLICE_LSP1_IN");
        const auto out_name = from_env("NEURALSPLICE_LSP1_OUT");
        if (in_name == out_name) throw std::runtime_error("input and output must differ");
        auto in = open_channel(sid, in_name);
        auto out = open_channel(sid, out_name);
        auto session = make_session();
        if (!session) throw std::runtime_error("cannot create Basalt session");
        const auto ctx = static_cast<size_t>(max_context);
        const auto vocab = static_cast<uint32_t>(n_vocab);
        size_t pos = 0;
        const bool draft = from_env("NEURALSPLICE_LSP1_HISTORY_DRAFT", false) == "1";
        const auto batch = from_env("NEURALSPLICE_LSP1_VERIFY_WIDTH", false);
        if (!batch.empty() && (batch.size() != 1 || batch[0] < '1' || batch[0] > '4'))
            throw std::runtime_error("verify width must be in 1..4");
        const auto width = static_cast<size_t>(batch.empty() ? 1 : batch[0] - '0');
        std::vector<uint32_t> history;
        if (draft) history.reserve(ctx);
        ready_file();
        for (;;) {
            const int availability = lsp1_wait(in.get(), 1.0);
            if (availability < 0) throw std::runtime_error("mailbox wait failed");
            if (!availability) continue;
            uint32_t flags = 0, shape[3]{};
            uint64_t bytes = 0;
            const void * record = lsp1_peek(in.get(), shape, &flags, &bytes);
            if (!record || shape[0] != 1 || shape[2] != 0 || shape[1] == 0 ||
                bytes != uint64_t(shape[1]) * sizeof(uint32_t) || bytes > lsp1_channel_capacity(in.get()) ||
                shape[1] > std::max<size_t>(ctx, 2))
                throw std::runtime_error("invalid u32 input shape");
            std::vector<uint32_t> words(shape[1]);
            std::memcpy(words.data(), record, static_cast<size_t>(bytes));
            lsp1_ack(in.get());
            const bool end = flags & LSP1_END_OF_SESSION;
            const uint32_t command = flags & ~(LSP1_END_OF_SESSION | LSP1_WANT_PIECES);

            if (command == (LSP1_RESET | LSP1_COMMIT) || command == LSP1_COMMIT) {
                if (words.size() != 1 || words[0] != UINT32_MAX)
                    throw std::runtime_error("only full session reset is implemented");
                if (end) return 0;
                session.reset();
                session = make_session();
                if (!session) throw std::runtime_error("cannot reset Basalt session");
                pos = 0;
                history.clear();
                continue;
            }
            Backend backend{*session, stop_ids, vocab};
            if (!command) {
                if (words.size() > ctx - pos ||
                    std::any_of(words.begin(), words.end(), [=](auto t) { return t >= vocab; }))
                    throw std::runtime_error("prompt outside context or vocabulary");
                // Use serial target semantics for both seeding and decoding until GPU parity is demonstrated.
                uint32_t pick = 0;
                for (const auto word : words) pick = backend.decode(word, pos++);
                if (draft) history.insert(history.end(), words.begin(), words.end());
                send(out.get(), &pick, 1, backend.is_eog(pick) ? 1u << LSP1_EOG_SHIFT : 0, end);
            } else if (command == LSP1_MANAGED) {
                if (words.size() != 2 || words[1] > 64)
                    throw std::runtime_error("invalid managed command");
                const auto k = static_cast<uint32_t>(std::min<size_t>(words[1], ctx - pos > 0 ? ctx - pos - 1 : 0));
                const auto t0 = std::chrono::steady_clock::now();
                const auto proposals = draft ? greedy::propose_from_history(history, words[0], width > 1 ? std::min<size_t>(k, width - 1) : k)
                                             : std::vector<uint32_t>{};
                using Micros = std::chrono::microseconds;
                const auto elapsed = std::chrono::duration_cast<Micros>(std::chrono::steady_clock::now() - t0).count();
                const auto draft_us = draft ? static_cast<uint32_t>(std::min<Micros::rep>(
                    elapsed, std::numeric_limits<uint32_t>::max())) : 0u;
                const greedy::Request req{words[0], k, pos, ctx, vocab};
                const auto round = width > 1 && !proposals.empty()
                    ? greedy::run_batched_round(backend, req, proposals.data(), proposals.size(), draft_us)
                    : greedy::run_greedy_round(backend, req, proposals.data(), proposals.size(), draft_us);
                if (draft) {
                    history.push_back(words[0]);
                    history.insert(history.end(), round.tokens.begin(), round.tokens.begin() + round.stats.accepted);
                }
                pos = round.next_pos;
                send(out.get(), round.tokens.data(), round.tokens.size(),
                     LSP1_MANAGED_DONE | (static_cast<uint32_t>(round.eog_ordinal) << LSP1_EOG_SHIFT), false);
                const uint32_t numbers[]{round.stats.offered, round.stats.accepted, round.stats.rows,
                                         round.stats.draft_us, round.stats.verify_us, round.stats.commit_us};
                send(out.get(), numbers, LSP1_MANAGED_STATS, 0, end);
            } else {
                throw std::runtime_error("this experimental worker supports only prompt, greedy managed decode, and full reset");
            }
            if (end) return 0;
        }
    } catch (const std::exception & e) {
        std::cerr << "neuralsplice-basalt: " << e.what() << '\n';
        return 1;
    }
}
