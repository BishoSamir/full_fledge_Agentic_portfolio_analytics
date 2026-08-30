import asyncio
import os
import unittest
from unittest.mock import AsyncMock, patch

os.environ.setdefault("OPENROUTER_API_KEY", "test-key")

from fastapi import HTTPException
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

import main
from advanced_analytics.main import generate_wallet_outputs
from workflow.llm_gateway import (
    DEFAULT_MODEL_PRIORITY,
    LLMGatewayUnavailableError,
)
from workflow.models import ComplianceReport


class WalletAnalyticsApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(main.app)

    def setUp(self):
        main.sessions.clear()
        main.session_locks.clear()

    def test_wallet_catalog_reports_every_configured_wallet(self):
        response = self.client.get("/wallets")

        self.assertEqual(response.status_code, 200)
        wallets = response.json()["wallets"]
        self.assertEqual([wallet["wallet_id"] for wallet in wallets], list(main.WALLET_IDS))
        by_id = {wallet["wallet_id"]: wallet for wallet in wallets}
        self.assertTrue(by_id["MASR41"]["analytics_available"])
        self.assertIsNotNone(by_id["MASR41"]["updated_at"])
        self.assertIsNotNone(by_id["MASR41"]["initial_date"])
        self.assertIsNotNone(by_id["MASR41"]["last_date"])
        for wallet_id in ("MASR54", "MASR73", "MISR50"):
            self.assertFalse(by_id[wallet_id]["analytics_available"])
            self.assertEqual(by_id[wallet_id]["detail"], "Analytics not generated yet.")

    def test_ui_serves_wallet_tabs(self):
        response = self.client.get("/ui/")

        self.assertEqual(response.status_code, 200)
        self.assertIn('id="walletTabs"', response.text)
        self.assertIn('id="analyticsTab"', response.text)
        self.assertIn('id="pretradeTab"', response.text)
        self.assertIn('id="modelSelect"', response.text)
        self.assertEqual(self.client.get("/ui/app.js").status_code, 200)
        self.assertEqual(self.client.get("/ui/pretrade.js").status_code, 200)
        self.assertEqual(self.client.get("/ui/styles.css").status_code, 200)

    def test_api_directory_only_advertises_available_routes(self):
        self.assertEqual(self.client.get("/health").json(), {"status": "ok"})
        response = self.client.get("/")

        self.assertEqual(response.status_code, 200)
        routes = response.json()["routes"]
        self.assertNotIn("memory", routes)
        self.assertEqual(routes["wallets"], "GET /wallets")
        self.assertEqual(routes["llm_models"], "GET /llm/models")
        self.assertEqual(routes["wallet_analytics"], "GET /wallets/{wallet_id}/analytics")
        self.assertEqual(routes["pretrade_securities"], "GET /wallets/{wallet_id}/pre-trade/securities")
        self.assertEqual(routes["pretrade_simulation"], "POST /wallets/{wallet_id}/pre-trade/simulations")
        self.assertEqual(routes["chat"], "POST /chat")
        self.assertEqual(self.client.post("/chat", json={"wallet_id": "MASR41"}).status_code, 422)

    def test_llm_model_catalog_exposes_ordered_configured_allowlist(self):
        response = self.client.get("/llm/models")

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["default_model_id"], DEFAULT_MODEL_PRIORITY[0])
        self.assertEqual(
            [entry["id"] for entry in payload["models"]],
            list(DEFAULT_MODEL_PRIORITY),
        )
        self.assertEqual(
            [entry["priority"] for entry in payload["models"]],
            [1, 2, 3, 4],
        )
        self.assertTrue(all(entry["label"] for entry in payload["models"]))

    def test_pretrade_endpoint_returns_before_after_portfolio_comparison(self):
        response = self.client.post(
            "/wallets/MASR41/pre-trade/simulations",
            json={
                "trades": [
                    {"security": "EGS60121C018", "side": "SELL", "quantity": 1000}
                ]
            },
        )

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["wallet_id"], "MASR41")
        self.assertIn("portfolio_impact", payload)
        self.assertIn("cash_impact", payload)
        self.assertEqual(len(payload["trade_impacts"]), 1)
        for removed_field in (
            "risk_observations", "risk_comparison", "mandate", "mandate_checks",
            "overall_status", "status_counts", "issuer_allocations",
        ):
            self.assertNotIn(removed_field, payload)
        for allocation_name in ("sector_allocations", "stock_allocations"):
            allocations = payload[allocation_name]
            self.assertEqual(
                [abs(row["weight_change_pct"]) for row in allocations],
                sorted((abs(row["weight_change_pct"]) for row in allocations), reverse=True),
            )
        self.assertNotIn("top_holdings_concentration", payload)

    def test_pretrade_security_picker_includes_held_and_new_candidates(self):
        response = self.client.get("/wallets/MASR41/pre-trade/securities")

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["wallet_id"], "MASR41")
        self.assertIsNotNone(payload["as_of_date"])
        self.assertIsNotNone(payload["portfolio_snapshot"])
        self.assertGreater(payload["portfolio_snapshot"]["nav_amount"], 0)
        self.assertGreater(payload["portfolio_snapshot"]["positions_count"], 0)
        self.assertAlmostEqual(
            payload["portfolio_snapshot"]["nav_amount"],
            payload["portfolio_snapshot"]["invested_value_amount"]
            + payload["portfolio_snapshot"]["cash_amount"],
        )
        self.assertTrue(payload["securities"])
        self.assertTrue(any(row["currently_held"] for row in payload["securities"]))
        self.assertTrue(any(not row["currently_held"] for row in payload["securities"]))
        self.assertTrue(
            {"isin", "reuters_code", "security_name", "current_quantity", "current_weight_pct"}
            .issubset(payload["securities"][0])
        )

    def test_wallet_scoped_chat_session_lifecycle(self):
        async def fake_agent(state):
            state["messages"].append(AIMessage(content=f"{state['wallet_id']} response"))
            return state

        with patch.object(main, "run_agent", side_effect=fake_agent):
            created = self.client.post(
                "/chat",
                json={"message": "Show my portfolio", "wallet_id": "MASR41"},
            )

        self.assertEqual(created.status_code, 200)
        created_body = created.json()
        session_id = created_body["session_id"]
        self.assertEqual(created_body["wallet_id"], "MASR41")
        self.assertEqual(created_body["response"], "MASR41 response")
        self.assertEqual(created_body["model_id"], DEFAULT_MODEL_PRIORITY[0])
        self.assertEqual(
            created_body["resolved_model_id"],
            DEFAULT_MODEL_PRIORITY[0],
        )

        mixed_wallet = self.client.post(
            "/chat",
            json={
                "message": "Try another portfolio",
                "session_id": session_id,
                "wallet_id": "MASR54",
            },
        )
        self.assertEqual(mixed_wallet.status_code, 409)

        sessions = self.client.get("/sessions")
        self.assertEqual(sessions.status_code, 200)
        self.assertEqual(sessions.json()["sessions"][0]["wallet_id"], "MASR41")
        self.assertEqual(
            sessions.json()["sessions"][0]["model_id"],
            DEFAULT_MODEL_PRIORITY[0],
        )

        session = self.client.get(f"/sessions/{session_id}")
        self.assertEqual(session.status_code, 200)
        self.assertEqual(session.json()["state"]["wallet_id"], "MASR41")
        self.assertEqual(
            session.json()["state"]["llm_model_id"],
            DEFAULT_MODEL_PRIORITY[0],
        )
        self.assertEqual(len(session.json()["state"]["messages"]), 2)

        with patch.object(
            main,
            "persist_session_memory",
            return_value={"status": "skipped", "reason": "Test lifecycle."},
        ):
            closed = self.client.delete(f"/sessions/{session_id}")

        self.assertEqual(closed.status_code, 200)
        self.assertEqual(closed.json()["status"], "closed")
        self.assertEqual(self.client.get(f"/sessions/{session_id}").status_code, 404)

    def test_selected_model_is_fixed_per_session_and_resolved_model_is_reported(self):
        preferred_model = "xiaomi/mimo-v2.5"
        resolved_model = "tencent/hy3"

        async def fake_agent(state):
            state["messages"].append(
                AIMessage(
                    content="Fallback response",
                    response_metadata={"model": resolved_model},
                )
            )
            return state

        with patch.object(main, "run_agent", side_effect=fake_agent):
            created = self.client.post(
                "/chat",
                json={
                    "message": "Use my selected model",
                    "wallet_id": "MASR41",
                    "model_id": preferred_model,
                },
            )

        self.assertEqual(created.status_code, 200)
        body = created.json()
        self.assertEqual(body["model_id"], preferred_model)
        self.assertEqual(body["resolved_model_id"], resolved_model)
        session_id = body["session_id"]
        self.assertEqual(main.sessions[session_id]["llm_model_id"], preferred_model)

        with patch.object(main, "run_agent", side_effect=fake_agent):
            continued = self.client.post(
                "/chat",
                json={
                    "message": "Continue without repeating the model",
                    "session_id": session_id,
                    "wallet_id": "MASR41",
                },
            )
        self.assertEqual(continued.status_code, 200)
        self.assertEqual(continued.json()["model_id"], preferred_model)

        changed = self.client.post(
            "/chat",
            json={
                "message": "Change the model",
                "session_id": session_id,
                "wallet_id": "MASR41",
                "model_id": "deepseek/deepseek-v4-pro",
            },
        )
        self.assertEqual(changed.status_code, 409)

    def test_unknown_model_is_rejected(self):
        response = self.client.post(
            "/chat",
            json={
                "message": "Use an unknown model",
                "wallet_id": "MASR41",
                "model_id": "unknown/not-configured",
            },
        )

        self.assertEqual(response.status_code, 422)
        self.assertIn("allowlist", response.json()["detail"])

    def test_gateway_exhaustion_is_sanitized_as_503(self):
        async def exercise():
            with patch(
                "workflow.graph.app.ainvoke",
                new=AsyncMock(
                    side_effect=LLMGatewayUnavailableError("private provider detail")
                ),
            ):
                try:
                    await main.run_agent(
                        {
                            "session_id": "test-session",
                            "llm_model_id": DEFAULT_MODEL_PRIORITY[0],
                        }
                    )
                except HTTPException as exc:
                    return exc
            return None

        error = asyncio.run(exercise())
        self.assertIsNotNone(error)
        self.assertEqual(error.status_code, 503)
        self.assertNotIn("private provider detail", error.detail)

    def test_wallet_analytics_preserves_metrics_and_serializes_nonfinite_values(self):
        response = self.client.get("/wallets/MASR41/analytics")

        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body["wallet_id"], "MASR41")
        self.assertEqual(len(body["analytics"]), 234)
        self.assertEqual(len(body["sections"]), 10)
        self.assertEqual(sum(len(section["entries"]) for section in body["sections"]), 234)
        self.assertIsNone(body["analytics"]["max_drawdown_last_21_days"])
        allocation_presentation = body["presentation"]["allocation_concentration"]
        self.assertEqual(allocation_presentation["summary"][0]["label"], "Invested portfolio weight")
        self.assertEqual(
            allocation_presentation["tables"]["sector_asset_allocation"]["columns"][1]["label"],
            "Portfolio allocation",
        )

    def test_every_wallet_json_metric_is_assigned_once_to_an_analytics_section(self):
        response = self.client.get("/wallets/MASR41/analytics")

        self.assertEqual(response.status_code, 200)
        body = response.json()
        metric_assignments = {}
        for section in body["sections"]:
            for entry in section["entries"]:
                metric_assignments.setdefault(entry["key"], []).append(section["id"])

        self.assertEqual(set(body["analytics"]), set(metric_assignments))
        self.assertTrue(all(len(assignments) == 1 for assignments in metric_assignments.values()))
        self.assertEqual(metric_assignments["portfolio_ewma_volatility"], ["market_risk"])
        self.assertEqual(metric_assignments["benchmark_ewma_volatility"], ["market_risk"])
        market_risk = next(section for section in body["sections"] if section["id"] == "market_risk")
        self.assertIn("EWMA", market_risk["headline"])

    def test_missing_and_unknown_wallet_analytics_are_not_silent(self):
        self.assertEqual(self.client.get("/wallets/MASR54/analytics").status_code, 404)
        self.assertEqual(self.client.get("/wallets/not-a-wallet/analytics").status_code, 404)

    def test_session_cannot_mix_wallet_contexts(self):
        async def exercise():
            session_id, state = await main.get_state(None, "hello", "MASR41", None)
            try:
                await main.get_state(session_id, "hello again", "MASR54", None)
            except HTTPException as exc:
                return state, exc
            return state, None

        state, error = asyncio.run(exercise())
        self.assertEqual(state["wallet_id"], "MASR41")
        self.assertIsNotNone(error)
        self.assertEqual(error.status_code, 409)

    def test_new_session_loads_shared_policy_and_wallet_specific_report(self):
        cached_report = ComplianceReport(
            is_compliant=True,
            summary="Cached MASR41 compliance review.",
        )
        cached = {
            "IPS_source_text": "Shared source IPS.",
            "IPS": {"cash_limit": "Cash must remain positive."},
            "compliance_report": cached_report,
            "compliance_review_ready": True,
        }

        async def exercise():
            with patch.object(main, "load_compliance_review", return_value=cached):
                return await main.create_initial_state(
                    "Is this wallet compliant?",
                    "new-session",
                    "MASR41",
                    DEFAULT_MODEL_PRIORITY[0],
                )

        state = asyncio.run(exercise())
        self.assertEqual(state["IPS_source_text"], "Shared source IPS.")
        self.assertEqual(state["IPS"], cached["IPS"])
        self.assertIs(state["compliance_report"], cached_report)
        self.assertTrue(state["compliance_review_ready"])


class WalletPipelineTests(unittest.TestCase):
    def test_missing_wallet_data_is_reported_without_generating_output(self):
        results = generate_wallet_outputs(("MASR54", "MASR73", "MISR50"))

        self.assertEqual([result["status"] for result in results], ["unavailable"] * 3)


if __name__ == "__main__":
    unittest.main()
