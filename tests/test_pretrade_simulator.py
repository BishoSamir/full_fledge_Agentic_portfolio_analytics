import unittest

import numpy as np
import pandas as pd

from pretrade_simulator import (
    PreTradeRequest,
    PreTradeSimulationError,
    normalize_snapshot,
    simulate_pretrade,
    summarize_current_snapshot,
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

    def simulate(self, request):
        return simulate_pretrade(
            request=request,
            portfolio=self.portfolio,
            market_prices=self.market_prices,
            security_master=self.master,
            benchmark_weights=self.weights,
        )

    def test_buying_an_unheld_security_returns_complete_before_after_comparison(self):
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
        for removed_field in (
            "risk_observations", "risk_comparison", "mandate", "mandate_checks",
            "overall_status", "status_counts", "issuer_allocations",
        ):
            self.assertNotIn(removed_field, result)
        self.assertIn("sector_allocations", result)
        self.assertIn("stock_allocations", result)
        for allocation_name in ("sector_allocations", "stock_allocations"):
            allocations = result[allocation_name]
            self.assertEqual(
                [abs(row["weight_change_pct"]) for row in allocations],
                sorted((abs(row["weight_change_pct"]) for row in allocations), reverse=True),
            )
            self.assertTrue(all("weight_before_pct" in row for row in allocations))
            self.assertTrue(all("weight_change_pct" in row for row in allocations))
        self.assertNotIn("top_holdings_concentration", result)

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
        current = result["portfolio_impact"]["current"]
        simulated = result["portfolio_impact"]["simulated"]
        self.assertAlmostEqual(
            current["nav_amount"], current["invested_value_amount"] + current["cash_amount"]
        )
        self.assertAlmostEqual(
            simulated["nav_amount"], simulated["invested_value_amount"] + simulated["cash_amount"]
        )
        self.assertAlmostEqual(
            sum(row["weight_before_pct"] for row in result["holdings"])
            + current["cash_weight_pct"],
            100.0,
        )
        self.assertAlmostEqual(
            sum(row["weight_after_pct"] for row in result["holdings"])
            + simulated["cash_weight_pct"],
            100.0,
        )

    def test_duplicate_security_lots_are_aggregated_before_valuation(self):
        aaa = self.portfolio.iloc[0].copy()
        first_lot = aaa.copy()
        second_lot = aaa.copy()
        for lot, fraction in ((first_lot, 0.4), (second_lot, 0.6)):
            lot["quantity/faceValue"] *= fraction
            lot["market_value"] *= fraction
            lot["percentage_to_net_asset"] *= fraction
        portfolio = pd.concat(
            [pd.DataFrame([first_lot, second_lot]), self.portfolio.iloc[[1]]],
            ignore_index=True,
        )

        result = simulate_pretrade(
            request=PreTradeRequest(
                trades=[{"security": "CCC", "side": "BUY", "quantity": 0.01}]
            ),
            portfolio=portfolio,
            market_prices=self.market_prices,
            security_master=self.master,
            benchmark_weights=self.weights,
        )

        aaa_holding = next(row for row in result["holdings"] if row["isin"] == "AAA")
        self.assertAlmostEqual(aaa_holding["quantity_before"], aaa["quantity/faceValue"])
        self.assertAlmostEqual(result["portfolio_impact"]["current"]["invested_value_amount"], 80.0)
        self.assertAlmostEqual(
            result["portfolio_impact"]["current"]["nav_amount"],
            result["portfolio_impact"]["current"]["invested_value_amount"]
            + result["portfolio_impact"]["current"]["cash_amount"],
        )

    def test_aggregate_weights_do_not_create_cash_in_a_fully_invested_portfolio(self):
        portfolio = self.portfolio.copy()
        portfolio.loc[0, "market_value"] = 60.04
        portfolio.loc[0, "quantity/faceValue"] = 60.04 / portfolio.loc[0, "market_price"]
        portfolio.loc[0, "percentage_to_net_asset"] = 0.60
        portfolio.loc[1, "market_value"] = 39.96
        portfolio.loc[1, "quantity/faceValue"] = 39.96 / portfolio.loc[1, "market_price"]
        portfolio.loc[1, "percentage_to_net_asset"] = 0.40

        snapshot, _ = normalize_snapshot(portfolio, None)
        summary = summarize_current_snapshot(snapshot)

        self.assertAlmostEqual(summary["nav_amount"], 100.0)
        self.assertAlmostEqual(summary["invested_value_amount"], 100.0)
        self.assertAlmostEqual(summary["cash_amount"], 0.0)

    def test_active_share_includes_cash_as_an_off_benchmark_holding(self):
        cash_portfolio = self.portfolio.iloc[[0]].copy()
        cash_portfolio.loc[:, "market_value"] = 80.0
        cash_portfolio.loc[:, "quantity/faceValue"] = 80.0 / cash_portfolio.iloc[0]["market_price"]
        cash_portfolio.loc[:, "percentage_to_net_asset"] = 0.80

        result = simulate_pretrade(
            request=PreTradeRequest(
                trades=[{"security": "CCC", "side": "BUY", "quantity": 0.01}]
            ),
            portfolio=cash_portfolio,
            market_prices=self.market_prices,
            security_master=self.master,
            benchmark_weights={"AAA": 1.0},
        )
        active_share = next(
            row for row in result["exposure_comparison"] if row["metric"] == "active_share_pct"
        )

        self.assertAlmostEqual(active_share["before"], 20.0)

    def test_latest_price_skips_a_non_positive_terminal_observation(self):
        prices = self.market_prices.copy()
        expected_price = float(prices.iloc[-2]["CCC"])
        prices.loc[prices.index[-1], "CCC"] = 0.0

        result = simulate_pretrade(
            request=PreTradeRequest(
                trades=[{"security": "CCC", "side": "BUY", "quantity": 0.01}]
            ),
            portfolio=self.portfolio,
            market_prices=prices,
            security_master=self.master,
            benchmark_weights=self.weights,
        )

        self.assertAlmostEqual(result["resolved_trades"][0]["reference_price"], expected_price)

    def test_trade_inputs_reject_non_finite_numbers(self):
        for field, value in (("quantity", float("inf")), ("estimated_execution_price", float("nan"))):
            trade = {"security": "AAA", "side": "BUY", "quantity": 1.0, field: value}
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                PreTradeRequest(trades=[trade])

    def test_snapshot_quantity_price_and_market_value_must_reconcile(self):
        portfolio = self.portfolio.copy()
        portfolio.loc[0, "market_value"] *= 2

        with self.assertRaisesRegex(PreTradeSimulationError, "do not reconcile"):
            simulate_pretrade(
                request=PreTradeRequest(
                    trades=[{"security": "CCC", "side": "BUY", "quantity": 0.01}]
                ),
                portfolio=portfolio,
                market_prices=self.market_prices,
                security_master=self.master,
                benchmark_weights=self.weights,
            )

    def test_oversell_is_rejected_before_the_basket_is_applied(self):
        with self.assertRaisesRegex(PreTradeSimulationError, "exceeds the current long position"):
            self.simulate(PreTradeRequest(trades=[{"security": "AAA", "side": "SELL", "quantity": 1000.0}]))

    def test_buy_that_exceeds_available_cash_is_rejected(self):
        with self.assertRaisesRegex(PreTradeSimulationError, "requires more cash than is available"):
            self.simulate(PreTradeRequest(trades=[{"security": "CCC", "side": "BUY", "quantity": 1000.0}]))

if __name__ == "__main__":
    unittest.main()
