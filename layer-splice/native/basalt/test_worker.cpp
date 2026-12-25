// SPDX-License-Identifier: Apache-2.0
// Host-only fake: real ModelSession interface and real LSP1; no CUDA/model.
#include "basalt/model/adapter.hpp"
#include <array>
#include <cassert>
#include <cstdlib>
#include <memory>
#include <string_view>
using namespace basalt::model;
int neuralsplice_basalt_worker(std::function<std::unique_ptr<ModelSession>()>, int, int64_t,
                               const std::vector<int32_t>&);

struct Target final : ModelSession {
    size_t pos = 0;
    int pending = 0;
    std::array<int32_t, 4> staged_states{};
    int32_t state = 4;
    Result prefill_chunk(const PrefillRequest&) override { std::abort(); }
    Result decode_window(const DecodeRequest& r) override {
        assert(!pending && r.pos == static_cast<int64_t>(pos) && r.n_tokens > 0 && r.n_tokens <= 4);
        assert(!r.sampling && (r.row_tokens || (r.n_tokens == 1 && r.next_token)));
        pending = r.n_tokens;
        auto staged = state;
        for (int i = 0; i < pending; ++i) {
            const auto token = r.tokens[i];
            const auto next = (staged + token + 1) % 23;
            staged = (staged * 3 + token) % 23;
            staged_states[i] = staged;
            if (r.row_tokens) r.row_tokens[i] = next;
            if (r.next_token && i == pending - 1) *r.next_token = next;
        }
        return {};
    }
    Result decode_kept(ModelSession* const* sessions, const int* kept, int n) override {
        assert(pending && n == 1 && sessions[0] == this && kept[0] >= 1 && kept[0] <= pending);
        state = staged_states[kept[0] - 1];
        pos += kept[0];
        pending = 0;
        return {};
    }
};

int main(int argc, char **argv) {
    if (argc != 9) return 2;
    for (int i = 1; i < argc; i += 2) {
        const std::string_view flag(argv[i]);
        const char *key = flag == "--session" ? "NEURALSPLICE_LSP1_SESSION" :
            flag == "--chan-in" ? "NEURALSPLICE_LSP1_IN" :
            flag == "--chan-out" ? "NEURALSPLICE_LSP1_OUT" :
            flag == "--ready-file" ? "NEURALSPLICE_LSP1_READY_FILE" : nullptr;
        if (!key || setenv(key, argv[i + 1], 1) != 0) return 2;
    }
    if (setenv("NEURALSPLICE_LSP1_HISTORY_DRAFT", "1", 1) != 0) return 2;
    return neuralsplice_basalt_worker([] { return std::make_unique<Target>(); }, 256, 512, {255});
}
