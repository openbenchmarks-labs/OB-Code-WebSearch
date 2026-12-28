import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from harness import run


class ResolveArmsTests(unittest.TestCase):
    def test_rejects_excluded_setup_and_qualified_arm(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            tools = root / "tools"
            tools.mkdir()
            (tools / "example.yaml").write_text(
                "setups:\n  example:\n    excluded: outside the validation runs\n",
                encoding="utf-8",
            )
            arms = {"example+search_only": ("example", "search_only")}
            with patch.object(run, "ROOT", root), patch.object(run.hook, "ARMS", arms):
                for name in ("example", "example+search_only"):
                    with self.subTest(name=name):
                        with self.assertRaisesRegex(SystemExit, "is excluded in tools/"):
                            run.resolve_arms(name)
