import math
import os
import unittest
from datetime import date, datetime, time
from unittest.mock import patch

os.environ.setdefault("OPENROUTER_API_KEY", "test-key")

from workflow.nodes import (
    _risk_manager_scalar_analytics,
    coordinator_node,
    risk_manager_node,
)
from workflow.graph import route_coordinator


class RiskManagerAnalyticsTests(unittest.TestCase):
    def test_filter_keeps_only_finite_non_temporal_json_scalars(self):
        analytics = {
            "sharpe_ratio": 1.25,
            "active_shares": 12,
            "within_limit": False,
            "status": "ready",
            "initial_date": "2026-01-04T00:00:00",
            "as_of_date": date(2026, 1, 28),
            "calculated_at": datetime(2026, 1, 28, 12, 30),
            "market_close": time(14, 30),
            "daily_returns": [0.01, -0.02],
            "sector_allocation": {"Banks": 0.35},
            "missing_metric": None,
            "undefined_metric": math.nan,
            "infinite_metric": math.inf,
        }

        self.assertEqual(
            _risk_manager_scalar_analytics(analytics),
            {
                "sharpe_ratio": 1.25,
                "active_shares": 12,
                "within_limit": False,
                "status": "ready",
            },
        )

    def test_filter_rejects_non_mapping_analytics(self):
        self.assertEqual(_risk_manager_scalar_analytics([]), {})
        self.assertEqual(_risk_manager_scalar_analytics(None), {})

    def test_node_sends_only_filtered_analytics_to_model(self):
        state = {
            "wallet_id": "MASR41",
            "portfolio_analytics": {
                "portfolio_volatility": 0.18,
                "last_date": "2026-01-28T00:00:00",
                "daily_portfolio_value": [100.0, 101.0],
                "sector_asset_allocation": {"Banks": 0.35},
            },
            "IPS": {"maximum_volatility": "Portfolio volatility must not exceed 20%."},
            "IPS_source_text": "The portfolio volatility must not exceed 20%.",
            "memory_context": {},
        }
        sentinel_report = object()

        with (
            patch(
                "workflow.nodes.risk_manager_llm.invoke_structured",
                return_value=sentinel_report,
            ) as invoke_structured,
            patch("workflow.nodes.save_compliance_review") as save_review,
        ):
            result = risk_manager_node(state)

        audit_text = invoke_structured.call_args.args[0][1].content
        analytics_block = audit_text.split(
            "CURRENT PORTFOLIO ANALYTICS — SCALAR VALUES ONLY", 1
        )[1].split("SUPPLEMENTARY MEMORY CONTEXT", 1)[0]
        self.assertIn('"portfolio_volatility": 0.18', analytics_block)
        self.assertNotIn("last_date", analytics_block)
        self.assertNotIn("daily_portfolio_value", analytics_block)
        self.assertNotIn("sector_asset_allocation", analytics_block)
        self.assertIs(result["compliance_report"], sentinel_report)
        self.assertTrue(result["compliance_review_ready"])
        save_review.assert_called_once_with(
            wallet_id="MASR41",
            source_policy="The portfolio volatility must not exceed 20%.",
            extracted_policies=state["IPS"],
            compliance_report=sentinel_report,
            portfolio_analytics=state["portfolio_analytics"],
        )

    def test_coordinator_routes_policy_then_wallet_review_then_chat(self):
        self.assertEqual(
            coordinator_node(
                {
                    "IPS_source_text": "",
                    "compliance_review_ready": False,
                }
            ),
            {"next_step": "policy_extractor"},
        )
        self.assertEqual(
            coordinator_node(
                {
                    "IPS_source_text": "Shared source policy",
                    "IPS": {"cash": "Cash must remain positive."},
                    "compliance_review_ready": False,
                }
            ),
            {"next_step": "risk_manager"},
        )
        self.assertEqual(
            coordinator_node(
                {
                    "IPS_source_text": "Shared source policy",
                    "IPS": {"cash": "Cash must remain positive."},
                    "compliance_review_ready": True,
                }
            ),
            {"next_step": "chatting"},
        )
        self.assertEqual(
            route_coordinator({"next_step": "policy_extractor"}),
            "policy_extractor",
        )
        self.assertEqual(
            route_coordinator({"next_step": "risk_manager"}),
            "risk_manager",
        )
        self.assertEqual(
            route_coordinator({"next_step": "chatting"}),
            "analytics_router",
        )


if __name__ == "__main__":
    unittest.main()
