import unittest

from fastapi import FastAPI
from fastapi.testclient import TestClient

from pretrade_api import (
    HISTORICAL_DATA_DIR,
    SECURITY_MASTER_PATH,
    _list_tradeable_securities,
    _load_benchmark_weights,
    _load_security_master,
    _load_security_prices,
    _read_portfolio,
    router,
    run_simulation,
)
from pretrade_simulator import PreTradeRequest, PreTradeSimulationError


class PreTradeApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        app = FastAPI()
        app.include_router(router)
        cls.client = TestClient(app)

    def test_historical_csvs_define_the_complete_tradeable_universe(self):
        payload = _list_tradeable_securities("MASR41")
        expected_codes = {
            path.stem.upper().removesuffix(".CA")
            for path in HISTORICAL_DATA_DIR.glob("*.csv")
        }
        securities = payload["securities"]

        self.assertEqual({security["code"] for security in securities}, expected_codes)
        self.assertEqual(len(securities), len(expected_codes))
        self.assertIn("ALCN", expected_codes)
        self.assertNotIn("CCAP", expected_codes)

    def test_egx100_master_maps_alcn_to_its_official_isin(self):
        master = _load_security_master()
        alcn = master.loc[master["reuters_code"] == "ALCN.CA"].iloc[0]

        self.assertTrue(SECURITY_MASTER_PATH.is_file())
        self.assertEqual(len(master), 101)
        self.assertEqual(alcn["ISIN_code"], "EGS42111C012")
        self.assertTrue(alcn["has_historical_price"])
        self.assertIn(alcn["ISIN_code"], _load_security_prices(master).columns)
        self.assertNotIn("ALCN.CA", _load_security_prices(master).columns)

    def test_benchmark_weights_are_decimal_and_normalized(self):
        weights = _load_benchmark_weights()

        self.assertTrue(weights)
        self.assertAlmostEqual(sum(weights.values()), 1.0)
        self.assertTrue(all(0 <= weight <= 1 for weight in weights.values()))

    def test_corrected_portfolio_identifiers_match_the_egx100_master(self):
        portfolio = _read_portfolio("MASR41")
        master = _load_security_master().set_index("reuters_code")
        expected_reuters_codes = {
            "Palm Hills Development": "PHDC.CA",
            "Talaat Moustafa Group": "TMGH.CA",
            "Madinet Nasr Housing": "MASR.CA",
            "Juhayna Food Industries": "JUFO.CA",
        }

        for instrument_name, reuters_code in expected_reuters_codes.items():
            with self.subTest(instrument_name=instrument_name):
                expected_isin = master.loc[reuters_code, "ISIN_code"]
                portfolio_isins = set(
                    portfolio.loc[
                        portfolio["name_of_the_instrument"] == instrument_name,
                        "ISIN_code",
                    ]
                )
                self.assertEqual(portfolio_isins, {expected_isin})

    def test_simulation_accepts_bare_egx_code_from_historical_folder(self):
        result = run_simulation(
            "MASR41",
            PreTradeRequest(
                trades=[
                    {"security": "ALCN", "side": "BUY", "quantity": 1},
                    {"security": "COMI", "side": "SELL", "quantity": 10},
                ]
            ),
        )

        self.assertEqual(result["wallet_id"], "MASR41")
        self.assertEqual(result["resolved_trades"][0]["reuters_code"], "ALCN.CA")
        self.assertNotIn("top_holdings_concentration", result)

    def test_btfh_history_provides_its_reference_price(self):
        result = run_simulation(
            "MASR41",
            PreTradeRequest(
                trades=[
                    {"security": "BTFH", "side": "BUY", "quantity": 1},
                    {"security": "COMI", "side": "SELL", "quantity": 10},
                ]
            ),
        )

        trade = result["resolved_trades"][0]
        self.assertEqual(trade["isin"], "EGS691G1C015")
        self.assertGreater(trade["reference_price"], 0)

    def test_security_without_historical_csv_cannot_be_traded(self):
        with self.assertRaisesRegex(PreTradeSimulationError, "Unknown security 'CCAP'"):
            run_simulation(
                "MASR41",
                PreTradeRequest(trades=[{"security": "CCAP", "side": "BUY", "quantity": 1}]),
            )

    def test_endpoint_normalizes_wallet_id_and_returns_the_same_contract(self):
        response = self.client.get("/wallets/masr41/pre-trade/securities")

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["wallet_id"], "MASR41")
        self.assertIn("portfolio_snapshot", payload)
        self.assertTrue(payload["securities"])

    def test_endpoint_rejects_unknown_wallet_before_reading_data(self):
        response = self.client.get("/wallets/unknown/pre-trade/securities")

        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.json()["detail"], "Unknown wallet: UNKNOWN")

    def test_endpoint_uses_pydantic_for_the_small_request_shape(self):
        invalid_requests = [
            {"trades": []},
            {"as_of_date": "not-a-date", "trades": [{"security": "ALCN", "side": "BUY", "quantity": 1}]},
            {"trades": [{"security": "   ", "side": "BUY", "quantity": 1}]},
            {"trades": [{"security": "ALCN", "side": "HOLD", "quantity": 1}]},
            {"trades": [{"security": "ALCN", "side": "BUY", "quantity": 0}]},
            {
                "trades": [
                    {
                        "security": "ALCN",
                        "side": "BUY",
                        "quantity": 1,
                        "estimated_execution_price": 0,
                    }
                ]
            },
        ]

        for request in invalid_requests:
            with self.subTest(request=request):
                response = self.client.post(
                    "/wallets/MASR41/pre-trade/simulations",
                    json=request,
                )
                self.assertEqual(response.status_code, 422)

    def test_endpoint_returns_business_validation_as_a_simple_422(self):
        response = self.client.post(
            "/wallets/MASR41/pre-trade/simulations",
            json={"trades": [{"security": "CCAP", "side": "BUY", "quantity": 1}]},
        )

        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json()["detail"], "Unknown security 'CCAP'. Use an ISIN or EGX code.")

    def test_fully_invested_wallet_requires_a_funded_buy_basket(self):
        response = self.client.post(
            "/wallets/MASR41/pre-trade/simulations",
            json={"trades": [{"security": "ALCN", "side": "BUY", "quantity": 1}]},
        )

        self.assertEqual(response.status_code, 422)
        self.assertEqual(
            response.json()["detail"],
            "The proposed basket requires more cash than is available in the portfolio.",
        )


if __name__ == "__main__":
    unittest.main()
