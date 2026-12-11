import hashlib
import hmac
import json
import os
import tempfile
import unittest
from unittest import mock

import billing
import workspace


class BillingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.env = mock.patch.dict(os.environ, {"USAGE_DIR": self.tmp.name})
        self.env.start()
        account = workspace.register("owner@example.com", "password123", "Owner", "Org")
        self.org_id = account["user"]["org"]["id"]

    def tearDown(self):
        self.env.stop()
        self.tmp.cleanup()

    def _event(self, event_type, **overrides):
        payload = {
            "id": "evt_test_1",
            "eventType": event_type,
            "object": {
                "id": "ch_1",
                "object": "checkout",
                "metadata": {"org_id": self.org_id, "plan": "starter"},
                "customer": {"id": "cust_1", "email": "owner@example.com"},
                "subscription": {
                    "id": "sub_1",
                    "current_period_end_date": "2027-01-10T00:00:00Z",
                    "metadata": {"org_id": self.org_id, "plan": "starter"},
                },
            },
        }
        payload.update(overrides)
        return payload

    def test_webhook_signature_verification(self):
        raw = b'{"id":"evt_1"}'
        secret = "whsec_test"
        signature = hmac.new(secret.encode(), raw, hashlib.sha256).hexdigest()
        self.assertTrue(billing.verify_webhook_signature(raw, signature, secret))
        self.assertFalse(billing.verify_webhook_signature(raw, "0" * 64, secret))
        self.assertFalse(billing.verify_webhook_signature(raw, signature, None))

    def test_checkout_completed_sets_the_plan_once(self):
        result = billing.apply_event(self._event("checkout.completed"))
        self.assertTrue(result["applied"])
        self.assertEqual(result["plan"], "starter")

        again = billing.apply_event(self._event("checkout.completed"))
        self.assertTrue(again["applied"])  # idempotent replay

        with workspace._LOCK:
            org = workspace._load()["orgs"][self.org_id]
        self.assertEqual(org["plan"], "starter")
        self.assertEqual(org["trial_ends"], "2027-01-10T00:00:00Z")
        self.assertEqual(org["subscription_id"], "sub_1")

    def test_cancellation_downgrades_to_trial(self):
        billing.apply_event(self._event("checkout.completed"))
        cancelled = self._event("subscription.canceled", id="evt_test_2")
        result = billing.apply_event(cancelled)
        self.assertEqual(result["plan"], "trial")

    def test_create_checkout_posts_org_metadata(self):
        seen = {}

        def fake_post(url, json, headers, timeout=30):
            seen["url"] = url
            seen["json"] = json
            seen["headers"] = headers
            return 200, {"checkout_url": "https://checkout.creem.io/ch_test", "status": "pending"}

        with mock.patch.dict(os.environ, {
                "CREEM_API_KEY": "test-key",
                "CREEM_PRODUCT_STARTER": "prod_starter_1"}):
            checkout = billing.create_checkout(
                plan="starter", org_id=self.org_id, email="owner@example.com",
                success_url="https://example.com/workspace?billing=active", _post=fake_post)
        self.assertEqual(checkout["checkout_url"], "https://checkout.creem.io/ch_test")
        self.assertEqual(seen["json"]["product_id"], "prod_starter_1")
        self.assertEqual(seen["json"]["metadata"], {"org_id": self.org_id, "plan": "starter"})
        self.assertEqual(seen["headers"]["x-api-key"], "test-key")

    def test_checkout_without_configuration_is_reported(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(billing.BillingNotConfigured):
                billing.create_checkout(
                    plan="starter", org_id=self.org_id, email="owner@example.com",
                    success_url="https://example.com/")


if __name__ == "__main__":
    unittest.main()
