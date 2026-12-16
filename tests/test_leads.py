import os
import tempfile
import unittest
from unittest import mock

import leads


class LeadTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.env = mock.patch.dict(os.environ, {"USAGE_DIR": self.tmp.name})
        self.env.start()

    def tearDown(self):
        self.env.stop()
        self.tmp.cleanup()

    def test_a_lead_is_saved_once_and_can_return(self):
        first = leads.add("Buyer@Example.com", "Example Co", source="checklist")
        second = leads.add("buyer@example.com", "Example Co", source="pilot")
        self.assertEqual(first["email"], "buyer@example.com")
        self.assertEqual(first["id"], second["id"])
        self.assertEqual(second["source"], "pilot")

    def test_invalid_email_is_rejected(self):
        with self.assertRaises(ValueError):
            leads.add("not-an-email")
