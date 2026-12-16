"""Fail-closed workspace storage tests.

An unreadable or malformed workspace must not be treated as an empty tenant
store. The old behaviour could silently overwrite real organisations, users and
projects with an empty object after the next mutation.
"""

import json
import os
import tempfile
import unittest
from unittest import mock

import workspace


class CorruptWorkspaceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.env = mock.patch.dict(os.environ, {"USAGE_DIR": self.tmp.name})
        self.env.start()

    def tearDown(self):
        self.env.stop()
        self.tmp.cleanup()

    def _path(self):
        return workspace._path()

    def _quarantines(self):
        return [p for p in os.listdir(self.tmp.name) if ".corrupt-" in p]

    def test_missing_workspace_is_empty(self):
        self.assertEqual(workspace._load(), workspace._empty())

    def test_valid_workspace_loads(self):
        self._path().write_text(json.dumps({"orgs": {}, "users": {}}), encoding="utf-8")
        self.assertEqual(workspace._load(), {"orgs": {}, "users": {}})

    def test_invalid_json_is_quarantined_and_raises(self):
        self._path().write_text("{not-json", encoding="utf-8")
        with self.assertRaises(workspace.WorkspaceCorrupted):
            workspace._load()
        self.assertFalse(self._path().exists())
        self.assertEqual(len(self._quarantines()), 1)

    def test_non_object_json_is_quarantined_and_raises(self):
        self._path().write_text("[]", encoding="utf-8")
        with self.assertRaises(workspace.WorkspaceCorrupted):
            workspace._load()
        self.assertFalse(self._path().exists())
        self.assertEqual(len(self._quarantines()), 1)


if __name__ == "__main__":
    unittest.main()