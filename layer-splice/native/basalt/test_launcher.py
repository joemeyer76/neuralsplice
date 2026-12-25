# SPDX-License-Identifier: Apache-2.0
import tempfile
from pathlib import Path
from unittest import TestCase, main
from unittest.mock import patch
import launcher


class TestLauncher(TestCase):
    def test_command_and_environment_are_isolated(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict("os.environ", {"NEURALSPLICE_LSP1_READY_FILE": "stale"}):
            here = Path(tmp)
            model = here / "model with spaces"
            exe = here / "basalt"
            model.touch()
            exe.touch()
            args = ["--basalt", str(exe), "--model", str(model), "--gpu", "1,0",
                    "--session", "test-1", "--chan-in", "in", "--chan-out", "out"]
            command, env = launcher.command(launcher.config(args))
            self.assertEqual(env["NEURALSPLICE_LSP1_VERIFY_WIDTH"], "1")
            self.assertEqual(command[command.index("--spec") + 1], "1")
            with self.assertRaises(SystemExit):
                launcher.config(args + ["--verify-width", "4"])
            batch, batch_env = launcher.command(launcher.config(args + ["--history-draft", "--verify-width", "4"]))
            self.assertEqual(batch_env["NEURALSPLICE_LSP1_VERIFY_WIDTH"], "4")
            self.assertEqual(batch[batch.index("--spec") + 1], "4")
            self.assertIn(str(model), command)
            self.assertEqual(command[command.index("--gpu") + 1], "1,0")
            self.assertEqual(command[command.index("--gpu-mode") + 1], "split")
            self.assertEqual(env["NEURALSPLICE_BASALT_WORKER"], "1")
            self.assertNotIn("NEURALSPLICE_LSP1_READY_FILE", env)
            self.assertEqual(launcher.os.environ["NEURALSPLICE_LSP1_READY_FILE"], "stale")
            with self.assertRaises(SystemExit):
                launcher.config(args + ["--gpu", "1,01"])
            with self.assertRaises(SystemExit):
                launcher.config(args + ["--chan-in", "../test"])
            with self.assertRaises(SystemExit):
                launcher.config(args + ["--layers", "1:3"])


if __name__ == "__main__":
    main()

