import asyncio
import os
import unittest
from unittest.mock import patch

os.environ.setdefault("GROQ_API_KEY", "test-key")

from fastapi import HTTPException
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

import main
from advanced_analytics.main import generate_wallet_outputs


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
        self.assertEqual(routes["wallet_analytics"], "GET /wallets/{wallet_id}/analytics")
        self.assertEqual(routes["pretrade_simulation"], "POST /wallets/{wallet_id}/pre-trade/simulations")
        self.assertEqual(routes["chat"], "POST /chat")
        self.assertEqual(self.client.post("/chat", json={"wallet_id": "MASR41"}).status_code, 422)

    def test_pretrade_endpoint_returns_before_after_risk_comparison(self):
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
        self.assertIn(payload["overall_status"], {"PASS", "REQUIRES_REVIEW", "BLOCKED"})
        risk_keys = {row["key"] for row in payload["risk_comparison"]}
        self.assertTrue({"sharpe_ratio", "beta", "historical_var_99_pct", "parametric_cvar_95_pct"}.issubset(risk_keys))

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

        session = self.client.get(f"/sessions/{session_id}")
        self.assertEqual(session.status_code, 200)
        self.assertEqual(session.json()["state"]["wallet_id"], "MASR41")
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
            session_id, state = await main.get_state(None, "hello", "MASR41")
            try:
                await main.get_state(session_id, "hello again", "MASR54")
            except HTTPException as exc:
                return state, exc
            return state, None

        state, error = asyncio.run(exercise())
        self.assertEqual(state["wallet_id"], "MASR41")
        self.assertIsNotNone(error)
        self.assertEqual(error.status_code, 409)


class WalletPipelineTests(unittest.TestCase):
    def test_missing_wallet_data_is_reported_without_generating_output(self):
        results = generate_wallet_outputs(("MASR54", "MASR73", "MISR50"))

        self.assertEqual([result["status"] for result in results], ["unavailable"] * 3)


if __name__ == "__main__":
    unittest.main()
