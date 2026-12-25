# SPDX-License-Identifier: Apache-2.0
"""Measure interleaved plain and managed greedy LSP1 runs with exact token comparison."""
import argparse
from contextlib import closing
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import time
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from layersplice import mailbox as mb

EOG_SHIFT = 16
TIMEOUT_NS = 5_000_000_000


def exchange(cmd, prompt, n, k, deadline):
    env = os.environ.copy()
    with tempfile.TemporaryDirectory(prefix="basalt-smoke-") as scratch:
        sid = "parity-" + uuid.uuid4().hex
        ready = Path(scratch) / "ready"
        prior = mb._SHM_DIR
        mb._SHM_DIR = scratch
        env["LSP1_SHM_DIR"] = scratch
        try:
            with closing(mb.ChannelWriter.create(sid, "in", (1, max(64, len(prompt))), "u32")) as writer:
                with closing(mb.ChannelWriter.create(sid, "out", (1, 65, 1), "u32")):
                    with closing(mb.ChannelReader.open(sid, "out", timeout_s=5)) as reader:
                        argv = [*cmd, "--session", sid, "--chan-in", "in", "--chan-out", "out",
                                "--ready-file", str(ready)]
                        with tempfile.TemporaryFile() as logs:
                            proc = subprocess.Popen(argv, env=env, stdout=logs, stderr=logs)
                            try:
                                while not ready.is_file():
                                    if proc.poll() is not None or time.monotonic() >= deadline:
                                        raise RuntimeError("worker did not signal readiness")
                                    time.sleep(0.05)
                                def call(words, flags=0):
                                    writer.send_frame(struct.pack("<" + "I" * len(words), *words),
                                                      (1, len(words)), flags, TIMEOUT_NS)
                                def recv():
                                    payload, shape, flags, ended = reader.recv_frame(TIMEOUT_NS)
                                    values = struct.unpack("<" + "I" * (len(payload) // 4), payload)
                                    if shape[:2] != (1, len(values)) or ended:
                                        raise RuntimeError(f"invalid reply shape or premature end: {shape}")
                                    return values, flags
                                def generate(mode):
                                    started = time.perf_counter()
                                    offered = accepted = rows = calls = rejects = peak = 0
                                    call(prompt)
                                    ids, flags = recv()
                                    if len(ids) != 1:
                                        raise RuntimeError("invalid seed reply")
                                    first = time.perf_counter()
                                    output = list(ids)
                                    while len(output) < n and not (flags >> EOG_SHIFT):
                                        calls += 1
                                        if mode:
                                            width = min(k, n - len(output) - 1)
                                            call([output[-1], width], mb.FLAG_MANAGED)
                                            ids, flags = recv()
                                            if flags & mb.FLAG_MANAGED_DONE != mb.FLAG_MANAGED_DONE:
                                                raise RuntimeError("worker did not acknowledge MANAGED")
                                            st, stat_flags = recv()
                                            offered += st[0]
                                            rejects += st[0] > st[1]
                                            peak = max(peak, st[2])
                                            accepted += st[1]
                                            rows += st[2]
                                            if stat_flags or len(st) != 6 or not (
                                                len(ids) == st[1] + 1 <= st[2] <= st[0] + 1 <= width + 1
                                            ):
                                                raise RuntimeError(f"invalid managed stats: {st}")
                                        else:
                                            call([output[-1]])
                                            ids, flags = recv()
                                            if len(ids) != 1:
                                                raise RuntimeError("invalid decode reply")
                                            rows += 1
                                        output.extend(ids)
                                    if len(output) > n:
                                        raise RuntimeError("too many output tokens")
                                    return dict(ids=output, managed=mode, offered=offered, accepted=accepted, rows=rows, calls=calls, rejects=rejects, peak=peak,
                                                ttft_ms=(first-started)*1000, decode_ms=(time.perf_counter()-first)*1000)
                                results = []
                                for mode in [False, True, True, False, False, True]:
                                    if results:
                                        call([0xFFFFFFFF], mb.FLAG_COMMIT | mb.FLAG_RESET)
                                    results.append(generate(mode))
                                reference = results[0]["ids"]
                                if any(r.pop("ids") != reference for r in results):
                                    raise RuntimeError("managed-vs-plain output diverged in performance panel")
                                call([0xFFFFFFFF], mb.FLAG_COMMIT | mb.FLAG_RESET | mb.FLAG_END_OF_SESSION)
                                if proc.wait(timeout=10):
                                    raise RuntimeError("worker did not exit cleanly")
                                import json
                                print(json.dumps({"tokens_per_run": len(reference), "runs": results}), flush=True)
                                return reference
                            except Exception as exc:
                                if proc.poll() is None:
                                    proc.terminate()
                                    try:
                                        proc.wait(timeout=5)
                                    except subprocess.TimeoutExpired:
                                        proc.kill()
                                        proc.wait()
                                logs.seek(0)
                                raise RuntimeError(f"{exc}\n{logs.read()[-3000:].decode(errors='replace')}") from exc
        finally:
            mb._SHM_DIR = prior


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prompt-ids", required=True, help="Comma-separated token IDs from this exact model/tokenizer")
    p.add_argument("--tokens", type=int, default=32)
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--startup-seconds", type=int, default=180)
    p.add_argument("command", nargs=argparse.REMAINDER)
    a = p.parse_args(argv)
    cmd = a.command[1:] if a.command[:1] == ["--"] else a.command
    try:
        prompt = [int(x) for x in a.prompt_ids.split(",")]
    except ValueError:
        p.error("prompt IDs must be comma-separated integers")
    if not cmd or not 1 <= len(prompt) <= 4096 or not all(0 <= x < 2**31 for x in prompt) or not (
        2 <= a.tokens <= 512 and 1 <= a.k <= 64 and 1 <= a.startup_seconds <= 900
    ):
        p.error("invalid or missing command, token IDs, or bounds")
    ids = exchange(cmd, prompt, a.tokens, a.k, time.monotonic() + a.startup_seconds)
    print(f"PASS: {len(ids)} greedy token IDs matched in all six runs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
