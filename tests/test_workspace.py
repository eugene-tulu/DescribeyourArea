import os
import tempfile
import unittest
from unittest import mock

import workspace


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.env = mock.patch.dict(os.environ, {"USAGE_DIR": self.tmp.name})
        self.env.start()

    def tearDown(self):
        self.env.stop()
        self.tmp.cleanup()

    def test_register_login_and_tenant_isolation(self):
        first = workspace.register("a@example.com", "password123", "A", "Org A")
        second = workspace.register("b@example.com", "password123", "B", "Org B")
        self.assertEqual(first["user"]["org"]["name"], "Org A")
        self.assertEqual(second["user"]["org"]["name"], "Org B")

        project = workspace.create_project(
            workspace.auth_user(first["token"]),
            {"name": "Site A", "portfolio": "Portfolio A",
             "geojson": {"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 0]]]}},
        )
        self.assertEqual(project["version"], 1)
        self.assertEqual(len(workspace.list_projects(workspace.auth_user(first["token"]))), 1)
        self.assertEqual(workspace.list_projects(workspace.auth_user(second["token"])), [])
        self.assertIsNone(workspace.project(workspace.auth_user(second["token"]), project["id"]))

    def test_comment_increments_version_and_is_attributed(self):
        account = workspace.register("owner@example.com", "password123", "Owner", "Org")
        user = workspace.auth_user(account["token"])
        project = workspace.create_project(
            user,
            {"name": "Site", "geojson": {"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 0]]]}},
        )
        updated = workspace.update_project(user, project["id"], {"comment": "Check the eastern edge."})
        self.assertEqual(updated["version"], 2)
        self.assertEqual(len(updated["comments"]), 1)
        self.assertEqual(updated["comments"][0]["by"], "owner@example.com")

    def test_login_rejects_wrong_password(self):
        workspace.register("owner@example.com", "password123", "Owner", "Org")
        with self.assertRaises(ValueError):
            workspace.login("owner@example.com", "wrong-password")

    def test_portfolio_import_flags_overlap_and_keeps_sites(self):
        account = workspace.register("owner@example.com", "password123", "Owner", "Org")
        user = workspace.auth_user(account["token"])
        features = [
            {"type": "Feature", "properties": {"name": "A"},
             "geometry": {"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]]}},
            {"type": "Feature", "properties": {"name": "B"},
             "geometry": {"type": "Polygon", "coordinates": [[[0.5, 0.5], [1.5, 0.5], [1.5, 1.5], [0.5, 1.5], [0.5, 0.5]]]}},
        ]
        result = workspace.create_portfolio(user, {"features": features, "portfolio": "Test"})
        self.assertEqual(len(result["created"]), 2)
        self.assertEqual(result["quality"]["overlapping"], 2)
        self.assertTrue(result["created"][0]["quality"]["reasons"])
