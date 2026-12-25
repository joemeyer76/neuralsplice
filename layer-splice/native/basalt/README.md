# Experimental native Basalt worker

This branch is a source-only prototype, not a release or an acceleration claim. It links a local LSP1 worker into Basalt's own Qwen4 engine startup instead of sending HTTP requests to an existing Basalt server. Basalt still owns both GPUs and places layers, KV and recurrent state. The bridge initially accepts only Qwen4's whole-model two-card layer split, one local session, greedy raw token IDs, full reset and end of session. It will not silently accept sampling, export, partial commits, saved roots, vision or other unimplemented operations. It is not wired into automatic NeuralSplice discovery or end-user HTTP chat.

The optional history drafter proposes tokens from a matching suffix. The default remains one-row verification. Opt in with `--history-draft --verify-width 4` to pass candidate rows to Basalt's native verifier together and commit only the matching prefix plus the anchor. The next visible token comes from the target and is not ingested until the next round. This internal prefix commit does not enable the external LSP1 partial-commit command.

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

The smoke test checks plain vs. managed greedy IDs and a full reset. For an interleaved decoding benchmark, replace `parity_smoke.py` with `benchmark_windows.py`, use `--tokens 128` for the harness, and add `--verify-width 4` to the launcher. The harness reports first-token and decode times separately and counts offered, accepted, and evaluated rows. The first plain run can include graph capture; compare warm runs and check the exact IDs before interpreting time. See [VALIDATION.md](VALIDATION.md) for the measurements and limits.

No binaries, model weights, private prompts or machine configurations ship with this prototype.

Licensing: new NeuralSplice adapter code follows the repository's Apache-2.0 license. The downstream patch includes Basalt context; see [Basalt's MIT license](https://github.com/jesdga95/basalt/blob/v0.8.0/LICENSE) and the included license notice.
