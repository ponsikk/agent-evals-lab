"""Startup tests for the Windows host without opening WebView2."""

import json
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

from desktop import windows


class DesktopImageStartup(unittest.TestCase):
    def commands(self, local_image):
        commands = []

        def run(_, *args, timeout):
            commands.append(args)
            if args[:2] == ("image", "ls"):
                return local_image
            if args[:2] == ("compose", "port"):
                return "127.0.0.1:8765"
            return ""

        with (
            patch.object(windows, "repository", return_value=Path.cwd()),
            patch.object(windows, "docker", side_effect=run),
            patch.object(windows, "build_opener") as opener,
        ):
            opener.return_value.open.return_value = BytesIO(json.dumps({"status": "ok"}).encode())
            self.assertEqual(windows.start_stack(lambda *_: None), "http://127.0.0.1:8765")
        return commands

    def test_existing_image_skips_build(self):
        commands = self.commands("f8d2ad172f20")
        self.assertFalse(any(command[:2] == ("compose", "build") for command in commands))
        self.assertIn(("compose", "up", "--no-build", "-d", "--wait", "--wait-timeout", "180"), commands)

    def test_missing_image_is_built_before_up(self):
        commands = self.commands("")
        stages = [command[:2] for command in commands]
        self.assertLess(stages.index(("image", "ls")), stages.index(("compose", "build")))
        self.assertLess(stages.index(("compose", "build")), stages.index(("compose", "up")))


if __name__ == "__main__":
    unittest.main()
