# Dual-RTX 5080 validation

- Adapter source: `4fe6fa67aee1c17c245abd80b7578e6e1c143a23`; Basalt v0.8.0 source `bb70ebecd4fa0a0413aceaa42922f36b3fe810b7`.
- Ubuntu WSL on Windows, CUDA 13.3.33, GCC 15.2.0, SM120. The full `basalt` target compiled and linked. No native Windows GPU execution is claimed.
- Qwen4-35B-A3B NVFP4 pack; int8 KV, 2,048 positions, one request slot, Basalt layer split. The runtime log placed layers 0–19 on GPU 0 and 20–39 on GPU 1 and recorded 5,120 expert slots on each card.
- On one 17-token synthetic prompt returned by the model's tokenizer (IDs `760,14991,3150,11140,2943,6105,14273,11,7840,17024,78902,11,321,799,2438,2306,13`), 32 greedy output IDs matched the official v0.8.0 stock Linux build exactly. The same worker also reproduced its output after independent full resets.
- Timed check on the same seeded prompt in one resident experimental worker: six reset-separated 128-token completions, order plain/managed/managed/plain/plain/managed. All six sequences matched. Time below runs from the first returned token to the last decode reply, including mailbox overhead; initial model load and prompt time are separate.

| Mode | Warm decode time for 127 additional tokens | Verified target rows | History proposals accepted |
|---|---:|---:|---:|
| Plain | 629.7, 630.7 ms | 127 per run | none |
| Managed, serial verification | 631.2, 631.2, 631.4 ms | 127 per run | 1 of 18 per run |

The initial plain run warmed the engine and took 735.9 ms for decoding, so it is shown here but excluded from the warm comparison. Warm time to first token was about 83–84 ms in both modes. History drafting did not reduce target work or show a measurable speed advantage in this narrow test. This is not a mixed-workload benchmark or a comparison against a newer inference runtime. Sampling, tool calls, long-context parity, and HTTP/Hermes use remain outside the prototype's validated surface.

## Opt-in four-row verifier

Built the worker with CUDA 13.3 under WSL and confirmed the target split placed layers 0–19 on one RTX 5080 and 20–39 on the other. Qwen4-35B-A3B NVFP4, int8 KV, 2,048 configured context, one session. Both modes used the same build with the same four-row capacity. For each prompt, the six-run order was plain, managed, managed, plain, plain, managed, with full reset between runs. Each run produced the same 128 greedy token IDs as its plain baseline. The first plain run is excluded from warm medians.

| Fixture | Plain warm decode | Batched warm decode | History proposals accepted |
| --- | ---: | ---: | ---: |
| General synthetic prompt | 624 ms | 628 ms | 1 of 18 |
| Highly repetitive synthetic prompt | 626 ms | 195 ms | 95 of 95 |

Decode timings exclude the first token. General warm first-token latency was 83–84 ms in both modes. Repetitive warm first-token latency was about 570 ms in both modes; the whole-response reduction there was about 36%, not 3.2×. The repetitive test cut target windows from 127 to 32; the general test cut them from 127 to 126 but evaluated 144 rows instead of 127. Capture logs showed real four-row windows, and the general fixture exercised a rejected suffix. Host tests also cover stateful rollback, exact stop-token handling, bounds, and reset over LSP1.

To reproduce with `benchmark_windows.py --tokens 128 --k 3`, the general prompt IDs were `760,14991,3150,11140,2943,6105,14273,11,7840,17024,78902,11,321,799,2438,2306,13`. The repetition fixture used the eight-ID sequence `760,14991,3150,11140,2943,6105,14273,11` fourteen times followed by its first five IDs. These are synthetic fixtures for this exact tokenizer, not a production workload. The adapter's proposals came exclusively from observed history; Basalt also loaded its pack's built-in draft head at width four, but the worker did not request its proposals.

No production promotion. The benefit was confined to the contrived high-acceptance case, and this worker still lacks production HTTP/Hermes feature parity. The existing default and long-context service stayed unchanged. Greedy parity here is not a guarantee across inputs, context lengths, hardware, or sampled output.
