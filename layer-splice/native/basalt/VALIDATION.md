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
