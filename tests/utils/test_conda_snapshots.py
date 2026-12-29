"""Inventory exports must never overwrite history or report partial success."""

from datetime import datetime
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zoneinfo import ZoneInfo


SPEC = importlib.util.spec_from_file_location(
    "conda_snapshots", Path(__file__).resolve().parents[2] / "scripts/export_conda_snapshots.py"
)
snapshot = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(snapshot)


def discovery(command, environment=None):
    if command[1:] == ["info", "--json"]:
        return json.dumps({"conda_version": "25", "platform": "linux-64"})
    if command[1:] == ["env", "list", "--json"]:
        return json.dumps({"envs": ["/envs/paw"]})
    if command[1:] == ["rev-parse", "HEAD"]:
        return "test-commit\n"
    if command[1:] == ["status", "--porcelain"]:
        return ""
    raise AssertionError(command)


class SnapshotTests(unittest.TestCase):
    def test_credentials_removed_but_local_references_preserved(self):
        raw = {"url": "https://user:secret@host/t/secret/pkg?token=secret&version=2",
               "local": "file:///tmp/package.whl"}
        clean = snapshot.sanitize(raw)
        self.assertNotIn("secret", clean["url"])
        self.assertIn("version=2", clean["url"])
        self.assertEqual(clean["local"], raw["local"])

    def test_timestamp_collision_preserves_existing_snapshot(self):
        now = datetime(2026, 10, 12, tzinfo=ZoneInfo("Asia/Shanghai"))
        with tempfile.TemporaryDirectory() as directory:
            dest = Path(directory) / now.strftime("%Y%m%dT%H%M%S_%f%z")
            dest.mkdir()
            status = dest / "status.json"
            status.write_text('{"status":"complete"}\n')
            original = status.read_bytes()
            args = ["export", "--conda", "conda", "--envs", "paw", "--output-dir", directory]
            with patch.object(snapshot, "run", side_effect=discovery), \
                 patch.object(snapshot, "datetime") as clock, \
                 patch.object(snapshot.sys, "argv", args), \
                 patch.object(snapshot, "collect") as collect:
                clock.now.return_value = now
                self.assertEqual(snapshot.main(), 1)
                collect.assert_not_called()
            self.assertEqual(status.read_bytes(), original)

    def test_failed_collection_is_explicitly_marked_failed(self):
        with tempfile.TemporaryDirectory() as directory:
            args = ["export", "--conda", "conda", "--envs", "paw", "--output-dir", directory]
            with patch.object(snapshot, "run", side_effect=discovery), \
                 patch.object(snapshot.sys, "argv", args), \
                 patch.object(snapshot, "collect", side_effect=RuntimeError(
                     "paw: python -m pip freeze (exit 1)"
                 )):
                self.assertEqual(snapshot.main(), 1)
            dest, = Path(directory).iterdir()
            status = json.loads((dest / "status.json").read_text())
            self.assertEqual(status["status"], "failed")
            self.assertIn("paw: python -m pip freeze", status["error"])
            self.assertFalse((dest / "README.md").exists())


if __name__ == "__main__":
    unittest.main()
