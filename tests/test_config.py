"""Check local credential loading without using real credentials or HTTP."""

import json
from pathlib import Path
import runpy
import tempfile
import unittest


class LocalConfigTests(unittest.TestCase):
    def load(self, local=None):
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "config.py"
            config.write_text((Path(__file__).resolve().parents[1] / "config.py").read_text())
            if local is not None:
                config.with_name("config.local.json").write_text(json.dumps(local))
            return runpy.run_path(str(config))

    def test_shared_defaults_have_no_credentials(self):
        config = self.load()
        self.assertEqual((config["TEAM_NAME"], config["PASSWORD"]), ("", ""))
        self.assertTrue(config["SERVER"])

    def test_local_credentials_override_defaults(self):
        config = self.load({"TEAM_NAME": "offline-test", "PASSWORD": "test-only"})
        self.assertEqual((config["TEAM_NAME"], config["PASSWORD"]), ("offline-test", "test-only"))

    def test_invalid_local_values_are_rejected(self):
        for value in ([], {"PASSWORD": 123}):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.load(value)


if __name__ == "__main__":
    unittest.main()
