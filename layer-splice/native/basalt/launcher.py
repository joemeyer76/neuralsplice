# SPDX-License-Identifier: Apache-2.0
"""Launch the explicitly patched Basalt executable against one local LSP1 session."""
import argparse
import os
from pathlib import Path
import re
import subprocess

_NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")
_CARDS = re.compile(r"[0-9]{1,2},[0-9]{1,2}")


def config(argv=None):
    p = argparse.ArgumentParser(allow_abbrev=False, description=__doc__)
    p.add_argument("--basalt", type=Path, required=True, help="Basalt binary built with the in-tree bridge patch")
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--gpu", required=True, help="Two distinct local CUDA card indexes, e.g. 0,1")
    p.add_argument("--n-ctx", type=int, default=2048)
    p.add_argument("--session", required=True)
    p.add_argument("--chan-in", required=True)
    p.add_argument("--chan-out", required=True)
    p.add_argument("--ready-file", type=Path)
    p.add_argument("--history-draft", action="store_true", help="Experimental history proposals")
    p.add_argument("--verify-width", type=int, choices=range(1, 5), default=1)
    p.add_argument("--layers", choices=["0:-1"], default="0:-1")
    p.add_argument("--first", action="store_true")
    p.add_argument("--last", action="store_true")
    a = p.parse_args(argv)
    if a.verify_width > 1 and not a.history_draft:
        p.error("--verify-width >1 requires --history-draft")
    if not _CARDS.fullmatch(a.gpu) or len(set(map(int, a.gpu.split(",")))) != 2:
        p.error("--gpu must name two distinct cards")
    if not (1 <= a.n_ctx <= 262144):
        p.error("--n-ctx must be in 1..262144")
    if any(not _NAME.fullmatch(x) for x in (a.session, a.chan_in, a.chan_out)) or a.chan_in == a.chan_out:
        p.error("invalid or duplicate mailbox name")
    if not a.basalt.is_file() or not a.model.is_file():
        p.error("--basalt and --model must be existing files")
    if a.ready_file and (a.ready_file.exists() or not a.ready_file.absolute().parent.is_dir()):
        p.error("the optional readiness file must be new in an existing directory")
    return a


def command(a):
    env = os.environ.copy()
    env.update(NEURALSPLICE_BASALT_WORKER="1", NEURALSPLICE_LSP1_SESSION=a.session,
               NEURALSPLICE_LSP1_IN=a.chan_in, NEURALSPLICE_LSP1_OUT=a.chan_out)
    env.pop("NEURALSPLICE_LSP1_READY_FILE", None)
    env["NEURALSPLICE_LSP1_HISTORY_DRAFT"] = "1" if a.history_draft else "0"
    env["NEURALSPLICE_LSP1_VERIFY_WIDTH"] = str(a.verify_width)
    if a.ready_file:
        env["NEURALSPLICE_LSP1_READY_FILE"] = str(a.ready_file.absolute())
    opts = [str(a.basalt.resolve()), "--model", str(a.model.resolve()), "--serve",
            "--gpu", a.gpu, "--gpu-mode", "split", "--max-running", "1",
            "--max-context", str(a.n_ctx), "--spec", str(a.verify_width), "--suffix-draft", "0", "--kv", "int8",
            "--prompt-cache", "0", "--conversation-cache-slots", "0"]
    return opts, env


def main(argv=None):
    opts, env = command(config(argv))
    if os.name != "nt":
        os.execve(opts[0], opts, env)
    with subprocess.Popen(opts, env=env, stdin=subprocess.DEVNULL) as child:
        try:
            return child.wait()
        except KeyboardInterrupt:
            child.terminate()
            return child.wait()


if __name__ == "__main__":
    raise SystemExit(main())


