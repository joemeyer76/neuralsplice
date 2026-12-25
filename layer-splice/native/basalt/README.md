# Experimental native Basalt worker

This branch is a source-only prototype, not a release or an acceleration claim. See [dual-RTX 5080 validation](VALIDATION.md) for the live CUDA results. It links a local LSP1 worker into Basalt's own Qwen4 engine startup instead of sending HTTP requests to an existing Basalt server. Basalt still owns both GPUs and places layers, KV and recurrent state. The bridge initially accepts only Qwen4's whole-model two-card layer split, one local session, greedy raw token IDs, full reset and end of session. It will not silently accept sampling, export, partial commits, saved roots, vision or other unimplemented operations. It is not wired into automatic NeuralSplice discovery or end-user HTTP chat.

The optional history drafter proposes only tokens from a matching suffix. The target verifies one row at a time and commits only rows it actually evaluated. The correction token is never ingested early. This validates an integration seam, not a faster batched verifier.

## Pins and opt-in build

- Build a **separate** Basalt checkout at [v0.8.0](https://github.com/jesdga95/basalt/tree/v0.8.0), commit `bb70ebecd4fa0a0413aceaa42922f36b3fe810b7`.
- Follow [Basalt's build prerequisites](https://github.com/jesdga95/basalt/blob/v0.8.0/docs/building.md) for a Blackwell/CUDA 13 toolchain. The worker requires C++20 (as does Basalt). Run the driver and worker on the same OS/surface; do not try to share LSP1 mailboxes across Windows and WSL.
- From the NeuralSplice checkout, use absolute checkout paths and keep the stock build available for comparison:

```sh
worker="$PWD/layer-splice/native/basalt"
basalt=/absolute/path/to/separate/basalt
git -C "$basalt" apply --check "$worker/basalt-v0.8.0-worker-hook.patch"
git -C "$basalt" apply "$worker/basalt-v0.8.0-worker-hook.patch"
cmake -S "$basalt" -B "$basalt/build-neuralsplice" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120 \
    -DBASALT_MODELS=qwen4exp -DBASALT_NEURALSPLICE_DIR="$worker"
cmake --build "$basalt/build-neuralsplice" --target basalt
```

The hook is built only when `BASALT_NEURALSPLICE_DIR` is supplied. It is enabled per child process by `launcher.py`, never by editing a global environment or the production router. Check the Basalt build log for the actual binary location.

## Verification

Host-only tests; no NVIDIA driver, model, or GPU required. The worker integration test uses real public Basalt headers, the production LSP1 C transport and a synthetic, stateful target.

```sh
bash "$worker/test-managed-round.sh"
bash "$worker/test-worker.sh" "$basalt"
(cd "$worker" && python3 -m unittest -q test_launcher)
```

Once a CUDA-linked build is available on a test host, run the same mailbox harness against it. Make sure both cards have enough **free** memory for an independent model instance, that no default service needs to stop, and that the chosen prompt IDs are from the exact Basalt model tokenizer. Replace `1,2,3` with verified IDs from your test prompt.

```sh
python3 "$worker/parity_smoke.py" --prompt-ids 1,2,3 --tokens 32 --k 3 --startup-seconds 300 -- \
    python3 "$worker/launcher.py" --basalt /absolute/path/to/patched/basalt \
    --model /absolute/path/to/Qwen4-pack.basalt --gpu 0,1 --n-ctx 2048 --history-draft
```

The script checks plain versus managed raw greedy IDs and that a second full reset produces the original sequence. It is a smoke test, not comparison to unpatched Basalt. Before promotion, verify both GPUs and per-card placement, compare against **unpatched Basalt at the same revision** with the same pack/split/KV settings, and add mixed-prompt exact-token tests. Compare TTFT, decode rate and working memory separately. A separate batched verifier and explicit rollback certification would be needed before claiming a Neural Reflex speedup.

**Verified for this prototype:** patch applies cleanly at the pin; host-only mailbox, reset, and managed-round tests pass; the full CUDA build and narrow live dual-GPU raw-token parity passed under WSL. **Not verified:** native Windows execution, production/Hermes compatibility, batched verification, or a speedup. No binaries, model weights, benchmark prompts from users, or machine configurations ship with this branch.

Licensing: new NeuralSplice adapter code follows the repository's Apache-2.0 license. The downstream patch includes Basalt context; see [Basalt's MIT license](https://github.com/jesdga95/basalt/blob/v0.8.0/LICENSE) and the included license notice.
