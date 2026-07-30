import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from workflow.compliance_store import (
    load_compliance_review,
    save_compliance_review,
)
from workflow.models import ComplianceReport


class ComplianceStoreTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = TemporaryDirectory()
        self.store_path = Path(self.temporary_directory.name) / "reviews.json"
        self.source_policy = "No single holding may exceed 10% of portfolio NAV."
        self.extracted_policies = {
            "single_holding_limit": "Each holding must be at or below 10% of NAV."
        }

    def tearDown(self):
        self.temporary_directory.cleanup()

    def _report(self, summary: str, compliant: bool = True) -> ComplianceReport:
        return ComplianceReport(is_compliant=compliant, summary=summary)

    def test_policy_is_shared_while_reports_are_isolated_by_wallet(self):
        analytics_41 = {"cash": 5.0, "largest_holding": 8.0}
        analytics_54 = {"cash": 7.0, "largest_holding": 12.0}
        save_compliance_review(
            "MASR41",
            self.source_policy,
            self.extracted_policies,
            self._report("MASR41 passes."),
            analytics_41,
            path=self.store_path,
        )
        save_compliance_review(
            "masr54",
            self.source_policy,
            self.extracted_policies,
            self._report("MASR54 breaches the holding limit.", compliant=False),
            analytics_54,
            path=self.store_path,
        )

        wallet_41 = load_compliance_review(
            "MASR41", analytics_41, path=self.store_path
        )
        wallet_54 = load_compliance_review(
            "MASR54", analytics_54, path=self.store_path
        )
        wallet_73 = load_compliance_review(
            "MASR73", {"cash": 3.0}, path=self.store_path
        )

        for cached in (wallet_41, wallet_54, wallet_73):
            self.assertEqual(cached["IPS_source_text"], self.source_policy)
            self.assertEqual(cached["IPS"], self.extracted_policies)
        self.assertEqual(wallet_41["compliance_report"].summary, "MASR41 passes.")
        self.assertEqual(
            wallet_54["compliance_report"].summary,
            "MASR54 breaches the holding limit.",
        )
        self.assertTrue(wallet_41["compliance_review_ready"])
        self.assertTrue(wallet_54["compliance_review_ready"])
        self.assertFalse(wallet_73["compliance_review_ready"])
        self.assertEqual(wallet_73["compliance_report"], {})

        stored = json.loads(self.store_path.read_text(encoding="utf-8"))
        self.assertEqual(
            set(stored["wallet_reports"]),
            {"MASR41", "MASR54"},
        )

    def test_stale_wallet_analytics_reuses_policy_but_not_report(self):
        original_analytics = {"cash": 5.0}
        save_compliance_review(
            "MASR41",
            self.source_policy,
            self.extracted_policies,
            self._report("Original review."),
            original_analytics,
            path=self.store_path,
        )

        cached = load_compliance_review(
            "MASR41",
            {"cash": 4.0},
            path=self.store_path,
        )

        self.assertEqual(cached["IPS_source_text"], self.source_policy)
        self.assertEqual(cached["IPS"], self.extracted_policies)
        self.assertEqual(cached["compliance_report"], {})
        self.assertFalse(cached["compliance_review_ready"])

    def test_policy_change_invalidates_reports_from_the_previous_policy(self):
        analytics = {"cash": 5.0}
        save_compliance_review(
            "MASR41",
            self.source_policy,
            self.extracted_policies,
            self._report("Review under policy one."),
            analytics,
            path=self.store_path,
        )
        save_compliance_review(
            "MASR54",
            "No single holding may exceed 8% of portfolio NAV.",
            {"single_holding_limit": "Each holding must be at or below 8% of NAV."},
            self._report("Review under policy two."),
            analytics,
            path=self.store_path,
        )

        old_wallet = load_compliance_review(
            "MASR41",
            analytics,
            path=self.store_path,
        )
        self.assertEqual(old_wallet["compliance_report"], {})
        self.assertFalse(old_wallet["compliance_review_ready"])
        self.assertIn("8%", old_wallet["IPS_source_text"])


if __name__ == "__main__":
    unittest.main()
