import unittest

import numpy as np
import pandas as pd

from pretrade_simulator import (
    PreTradeRequest,
    PreTradeSimulationError,
    simulate_pretrade,
)


class PreTradeSimulatorTests(unittest.TestCase):
    def setUp(self):
        dates = pd.date_range("2025-01-01", periods=260, freq="B")
        sequence = np.linspace(0, 6 * np.pi, len(dates))
        self.market_prices = pd.DataFrame(
            {
                "AAA": 100 * np.cumprod(1 + 0.0008 + 0.008 * np.sin(sequence)),
                "BBB": 80 * np.cumprod(1 + 0.0004 + 0.006 * np.cos(sequence)),
                "CCC": 60 * np.cumprod(1 + 0.0006 + 0.010 * np.sin(sequence + 0.7)),
            },
            index=dates,
        )
        self.benchmark_prices = pd.Series(
            1000 * np.cumprod(1 + 0.0005 + 0.005 * np.sin(sequence + 0.3)),
            index=dates,
        )
        latest = self.market_prices.iloc[-1]
        self.portfolio = pd.DataFrame(
            [
                {
                    "ISIN_code": "AAA",
                    "name_of_the_instrument": "Alpha",
                    "quantity/faceValue": 60 / latest["AAA"],
                    "market_price": latest["AAA"],
                    "market_value": 60.0,
                    "percentage_to_net_asset": 0.60,
                    "date": dates[-1],
                },
                {
                    "ISIN_code": "BBB",
                    "name_of_the_instrument": "Beta",
                    "quantity/faceValue": 20 / latest["BBB"],
                    "market_price": latest["BBB"],
                    "market_value": 20.0,
                    "percentage_to_net_asset": 0.20,
                    "date": dates[-1],
                },
            ]
        )
        self.master = pd.DataFrame(
            [
                {"ISIN_code": "AAA", "reuters_code": "AAA.CA", "security_name": "Alpha", "sector": "Banks", "issuer": "Alpha Group"},
                {"ISIN_code": "BBB", "reuters_code": "BBB.CA", "security_name": "Beta", "sector": "Real Estate", "issuer": "Beta Group"},
                {"ISIN_code": "CCC", "reuters_code": "CCC.CA", "security_name": "Gamma", "sector": "Industrials", "issuer": "Gamma Group"},
            ]
        )
        self.weights = {"AAA": 0.50, "BBB": 0.25, "CCC": 0.25}
        self.mandate = {
            "id": "test-mandate",
            "version": "1",
            "risk_parameters": {"lookback_days": 252, "annual_risk_free_rate": 0.02, "annual_mar": 0.01},
            "rules": [
                {"id": "cash", "label": "Minimum cash", "group": "Exposure", "metric": "cash_weight_pct", "unit": "percent", "comparison": ">=", "hard_limit": 5.0, "warning_limit": 7.0},
                {"id": "volatility", "label": "Volatility cap", "group": "Risk", "metric": "annualized_volatility_pct", "unit": "percent", "comparison": "<=", "hard_limit": 100.0, "warning_limit": 90.0},
            ],
        }

    def simulate(self, request, mandate=None):
        return simulate_pretrade(
            request=request,
            portfolio=self.portfolio,
            market_prices=self.market_prices,
            benchmark_prices=self.benchmark_prices,
            security_master=self.master,
            benchmark_weights=self.weights,
            mandate=mandate or self.mandate,
        )

    def test_buying_an_unheld_security_recalculates_full_risk_comparison(self):
        result = self.simulate(PreTradeRequest(trades=[{"security": "CCC.CA", "side": "BUY", "quantity": 0.1}]))

        added = next(row for row in result["holdings"] if row["isin"] == "CCC")
        self.assertEqual(added["status"], "ADDED")
        added_impact = next(row for row in result["trade_impacts"] if row["isin"] == "CCC")
        self.assertEqual(added_impact["action"], "ADDED")
        self.assertEqual(added_impact["quantity_before"], 0)
        self.assertEqual(added_impact["quantity_after"], 0.1)
        self.assertLess(added_impact["cash_change_amount"], 0)
        self.assertLess(result["cash_impact"]["cash_after"], result["cash_impact"]["cash_before"])
        self.assertEqual(
            result["cash_impact"]["net_cash_change_amount"],
            result["portfolio_impact"]["change"]["cash_amount"],
        )
        self.assertEqual(result["risk_observations"], 252)
        risk_keys = {row["key"] for row in result["risk_comparison"]}
        self.assertIn("sharpe_ratio", risk_keys)
        self.assertIn("beta", risk_keys)
        self.assertIn("historical_var_99_pct", risk_keys)
        self.assertIn("parametric_cvar_95_amount", risk_keys)
        self.assertTrue(all(row["before"] is not None for row in result["risk_comparison"]))
        self.assertEqual(result["overall_status"], "PASS")

    def test_buying_more_and_selling_existing_positions_show_opposite_cash_impacts(self):
        buy_result = self.simulate(
            PreTradeRequest(trades=[{"security": "AAA", "side": "BUY", "quantity": 0.01}])
        )
        buy_impact = buy_result["trade_impacts"][0]
        self.assertEqual(buy_impact["action"], "INCREASED")
        self.assertGreater(buy_impact["quantity_after"], buy_impact["quantity_before"])
        self.assertLess(buy_impact["cash_change_amount"], 0)
        self.assertLess(
            buy_result["portfolio_impact"]["simulated"]["cash_amount"],
            buy_result["portfolio_impact"]["current"]["cash_amount"],
        )

        sell_result = self.simulate(
            PreTradeRequest(trades=[{"security": "AAA", "side": "SELL", "quantity": 0.01}])
        )
        sell_impact = sell_result["trade_impacts"][0]
        self.assertEqual(sell_impact["action"], "REDUCED")
        self.assertLess(sell_impact["quantity_after"], sell_impact["quantity_before"])
        self.assertGreater(sell_impact["cash_change_amount"], 0)
        self.assertGreater(
            sell_result["portfolio_impact"]["simulated"]["cash_amount"],
            sell_result["portfolio_impact"]["current"]["cash_amount"],
        )
        self.assertAlmostEqual(
            sell_result["cash_impact"]["cash_after"],
            sell_result["cash_impact"]["cash_before"]
            + sell_result["cash_impact"]["sale_proceeds_amount"]
            - sell_result["cash_impact"]["purchase_cost_amount"],
        )

    def test_current_weight_uses_current_nav_when_execution_price_changes_simulated_nav(self):
        reference_price = float(self.market_prices.iloc[-1]["AAA"])
        result = self.simulate(
            PreTradeRequest(
                trades=[
                    {
                        "security": "AAA",
                        "side": "BUY",
                        "quantity": 0.01,
                        "estimated_execution_price": reference_price * 1.5,
                    }
                ]
            )
        )

        holding = next(row for row in result["holdings"] if row["isin"] == "AAA")
        self.assertAlmostEqual(holding["weight_before_pct"], 60.0)
        self.assertAlmostEqual(result["trade_impacts"][0]["weight_before_pct"], 60.0)
        expected_nav_change = -0.01 * (reference_price * 1.5 - reference_price)
        self.assertAlmostEqual(result["portfolio_impact"]["change"]["nav_amount"], expected_nav_change)

    def test_multi_stock_basket_reports_each_action_and_one_reconciled_cash_bridge(self):
        result = self.simulate(
            PreTradeRequest(
                trades=[
                    {"security": "CCC.CA", "side": "BUY", "quantity": 0.05},
                    {"security": "AAA", "side": "SELL", "quantity": 0.01},
                    {"security": "BBB", "side": "BUY", "quantity": 0.01},
                ]
            )
        )

        impacts = {row["isin"]: row for row in result["trade_impacts"]}
        self.assertEqual(set(impacts), {"AAA", "BBB", "CCC"})
        self.assertEqual(impacts["AAA"]["action"], "REDUCED")
        self.assertEqual(impacts["BBB"]["action"], "INCREASED")
        self.assertEqual(impacts["CCC"]["action"], "ADDED")
        expected_cash_change = sum(row["cash_change_amount"] for row in impacts.values())
        self.assertAlmostEqual(result["cash_impact"]["net_cash_change_amount"], expected_cash_change)
        self.assertAlmostEqual(
            result["cash_impact"]["cash_after"] - result["cash_impact"]["cash_before"],
            expected_cash_change,
        )

    def test_oversell_is_blocked_before_risk_calculation(self):
        with self.assertRaisesRegex(PreTradeSimulationError, "exceeds the current long position"):
            self.simulate(PreTradeRequest(trades=[{"security": "AAA", "side": "SELL", "quantity": 1000.0}]))

    def test_configured_risk_limit_blocks_the_basket(self):
        mandate = {
            **self.mandate,
            "rules": [
                {"id": "tight-volatility", "label": "Tight volatility cap", "group": "Risk", "metric": "annualized_volatility_pct", "unit": "percent", "comparison": "<=", "hard_limit": 0.01, "warning_limit": 0.005},
            ],
        }
        result = self.simulate(PreTradeRequest(trades=[{"security": "AAA", "side": "SELL", "quantity": 0.01}]), mandate)

        self.assertEqual(result["overall_status"], "BLOCKED")
        self.assertEqual(result["mandate_checks"][0]["status"], "BLOCKED")

    def test_sector_rule_blocks_an_unclassified_security(self):
        master = self.master.copy()
        master.loc[master["ISIN_code"] == "AAA", "sector"] = "Unclassified"
        mandate = {
            **self.mandate,
            "rules": [
                {"id": "sector", "label": "Sector cap", "group": "Exposure", "metric": "max_sector_weight_pct", "unit": "percent", "comparison": "<=", "hard_limit": 100.0},
            ],
        }

        result = simulate_pretrade(
            request=PreTradeRequest(trades=[{"security": "AAA", "side": "SELL", "quantity": 0.01}]),
            portfolio=self.portfolio,
            market_prices=self.market_prices,
            benchmark_prices=self.benchmark_prices,
            security_master=master,
            benchmark_weights=self.weights,
            mandate=mandate,
        )

        self.assertEqual(result["overall_status"], "BLOCKED")
        self.assertTrue(any(check["id"] == "classification:AAA" for check in result["mandate_checks"]))


if __name__ == "__main__":
    unittest.main()
