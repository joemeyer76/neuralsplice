// SPDX-License-Identifier: Apache-2.0
// Host-only fake: real ModelSession interface and real LSP1; no CUDA/model.
#include "basalt/model/adapter.hpp"
#include <cassert>
#include <cstdlib>
#include <memory>
#include <string_view>
using namespace basalt::model;
int neuralsplice_basalt_worker(std::function<std::unique_ptr<ModelSession>()>, int, int64_t,
                               const std::vector<int32_t>&);

struct Target final : ModelSession {
    size_t pos = 0;
    bool pending = false;
    int32_t pending_token = 0;
    int32_t state = 4;
    Result prefill_chunk(const PrefillRequest&) override { std::abort(); }
    Result decode_window(const DecodeRequest& r) override {
        assert(!pending && r.pos == static_cast<int64_t>(pos) && r.n_tokens == 1);
        assert(r.next_token && !r.sampling);
        pending = true;
        pending_token = *r.tokens;
        *r.next_token = (state + pending_token + 1) % 23;
        return {};
    }
    Result decode_kept(ModelSession* const* sessions, const int* kept, int n) override {
        assert(pending && n == 1 && sessions[0] == this && kept[0] == 1);
        state = (state * 3 + pending_token) % 23;
        ++pos;
        pending = false;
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
