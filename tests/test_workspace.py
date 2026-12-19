import os
import tempfile
import unittest
from unittest import mock

import workspace
from pathlib import Path


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.env = mock.patch.dict(os.environ, {"USAGE_DIR": self.tmp.name})
        self.env.start()

    def tearDown(self):
        self.env.stop()
        self.tmp.cleanup()

    def _set_org(self, user, **fields):
        with workspace._LOCK:
            data = workspace._load()
            data["orgs"][user["org"]["id"]].update(fields)
            workspace._save(data)
        return workspace.auth_user(self._token_for(user))

    def _token_for(self, user):
        # Re-login to mint a fresh session carrying the updated org view.
        return workspace.login(user["email"], "password123")["token"]

    def test_refresh_passes_product_on_the_request(self):
        source = (Path(__file__).resolve().parents[1] / "refresh.py").read_text(encoding="utf-8")
        self.assertIn('GeoJSONRequest(geojson=row["geojson"], product=product)', source)
        self.assertNotIn("product=product,", source)

    def test_password_reset_token_is_single_use(self):
        account = workspace.register("reset@example.com", "password123", "Reset", "Org")
        token = workspace.create_reset("reset@example.com")
        self.assertTrue(token)
        self.assertIsNone(workspace.create_reset("unknown@example.com"))
        workspace.reset_password(token, "newpassword456")
        with self.assertRaises(ValueError):
            workspace.login("reset@example.com", "password123")
        self.assertEqual(workspace.login("reset@example.com", "newpassword456")["user"]["email"], "reset@example.com")
        with self.assertRaises(ValueError):
            workspace.reset_password(token, "anotherpassword789")
        self.assertEqual(account["user"]["email"], "reset@example.com")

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

    def test_comment_is_attributed_without_bumping_the_reading_version(self):
        account = workspace.register("owner@example.com", "password123", "Owner", "Org")
        user = workspace.auth_user(account["token"])
        project = workspace.create_project(
            user,
            {"name": "Site", "geojson": {"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 0]]]}},
        )
        updated = workspace.update_project(user, project["id"], {"comment": "Check the eastern edge."})
        self.assertEqual(updated["version"], 1)
        self.assertEqual(updated["comments"][-1]["by"], "owner@example.com")
        self.assertEqual(updated["comments"][-1]["text"], "Check the eastern edge.")
        self.assertEqual(len(updated["comments"]), 1)
        self.assertEqual(updated["comments"][0]["by"], "owner@example.com")

    def test_a_viewer_cannot_smuggle_a_rename_through_the_comment_key(self):
        owner = workspace.register("owner@example.com", "password123", "Owner", "Org")
        owner_user = workspace.auth_user(owner["token"])
        project = workspace.create_project(
            owner_user,
            {"name": "Site", "geojson": {"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 0]]]}},
        )
        owner_user = self._set_org(owner_user, plan="professional")
        project = workspace.project(owner_user, project["id"])
        invite = workspace.invite(owner_user, "viewer@example.com", "viewer")
        viewer = workspace.accept_invite(invite["token"], "password123", "Viewer")
        viewer_user = workspace.auth_user(viewer["token"])
        with self.assertRaises(PermissionError):
            workspace.update_project(viewer_user, project["id"], {
                "comment": None,
                "name": "RENAMED BY VIEWER",
                "review_status": "clear",
                "status": "read",
            })
        self.assertEqual(workspace.project(owner_user, project["id"])["name"], "Site")
        # A viewer may still leave a real comment.
        updated = workspace.update_project(viewer_user, project["id"], {"comment": "Looks right."})
        self.assertEqual(updated["comments"][0]["text"], "Looks right.")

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

    def test_trial_seat_limit_blocks_invites(self):
        account = workspace.register("owner@example.com", "password123", "Owner", "Org")
        user = workspace.auth_user(account["token"])
        with self.assertRaises(ValueError):
            workspace.invite(user, "second@example.com", "analyst")

    def test_expired_trial_blocks_writes_but_keeps_reads(self):
        account = workspace.register("owner@example.com", "password123", "Owner", "Org")
        user = workspace.auth_user(account["token"])
        project = workspace.create_project(
            user, {"name": "Site",
                   "geojson": {"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 0]]]}})
        user = self._set_org(user, trial_ends="2020-01-01T00:00:00+00:00")
        self.assertTrue(user["org"]["trial_expired"])
        with self.assertRaises(PermissionError):
            workspace.create_project(
                user, {"name": "Late",
                       "geojson": {"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 0]]]}})
        self.assertEqual(workspace.project(user, project["id"])["id"], project["id"])

    def test_legacy_dashboard_link_is_stored_on_the_workspace_row(self):
        account = workspace.register("owner@example.com", "password123", "Owner", "Org")
        user = workspace.auth_user(account["token"])
        project = workspace.create_project(
            user, {"name": "Site",
                   "geojson": {"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 0]]]}})
        linked = workspace.set_project_legacy_id(user, project["id"], "abc123legacy")
        self.assertEqual(linked["project_id"], "abc123legacy")
        self.assertEqual(workspace.project(user, project["id"])["project_id"], "abc123legacy")
        outsider = workspace.auth_user(
            workspace.register("other@example.com", "password123", "Other", "Org2")["token"])
        self.assertIsNone(workspace.set_project_legacy_id(outsider, project["id"], "zzz"))

    def test_api_keys_require_a_paid_plan(self):
        account = workspace.register("owner@example.com", "password123", "Owner", "Org")
        user = workspace.auth_user(account["token"])
        with self.assertRaises(PermissionError):
            workspace.create_api_key(user, "test")
        user = self._set_org(user, plan="professional")
        key = workspace.create_api_key(user, "test")
        self.assertTrue(key["key"].startswith("geocon_"))
