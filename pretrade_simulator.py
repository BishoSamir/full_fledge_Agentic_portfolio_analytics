"""Deterministic pre-trade portfolio and risk simulation.

This module is deliberately independent from the portfolio analytics workflow.
It accepts normalized holdings, market history, benchmark data, and a mandate,
then returns JSON-ready before/after comparisons for the API and UI.
"""

from __future__ import annotations

from dataclasses import dataclass
from statistics import NormalDist
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, field_validator


class PreTradeSimulationError(ValueError):
    """A request cannot be simulated from the approved inputs."""


class TradeLeg(BaseModel):
    security: str = Field(min_length=1)
    side: Literal["BUY", "SELL"]
    quantity: float = Field(gt=0)
    estimated_execution_price: float | None = Field(default=None, gt=0)

    @field_validator("security")
    @classmethod
    def normalize_security(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("security must not be empty")
        return normalized


class PreTradeRequest(BaseModel):
    as_of_date: str | None = None
    trades: list[TradeLeg] = Field(min_length=1)


DEFAULT_MANDATE: dict[str, Any] = {
    "id": "default-pretrade-mandate",
    "version": "1.0",
    "risk_parameters": {
        "annual_risk_free_rate": 0.0,
        "annual_mar": 0.0,
        "ewma_lambda": 0.94,
        "lookback_days": 252,
    },
    "rules": [],
    "restricted_securities": [],
}


@dataclass(frozen=True)
class ResolvedTrade:
    isin: str
    reuters_code: str
    security_name: str
    side: str
    quantity: float
    signed_quantity: float
    reference_price: float
    execution_price: float


RISK_METRICS: tuple[dict[str, str], ...] = (
    {"category": "Return & loss pattern", "key": "annualized_return_pct", "label": "Annualized return", "unit": "percent", "direction": "higher"},
    {"category": "Return & loss pattern", "key": "average_daily_return_pct", "label": "Average daily return", "unit": "percent", "direction": "higher"},
    {"category": "Return & loss pattern", "key": "average_positive_return_pct", "label": "Average positive return", "unit": "percent", "direction": "higher"},
    {"category": "Return & loss pattern", "key": "average_negative_return_pct", "label": "Average negative return", "unit": "percent", "direction": "lower"},
    {"category": "Return & loss pattern", "key": "gain_over_pain", "label": "Gain over pain", "unit": "ratio", "direction": "higher"},
    {"category": "Return & loss pattern", "key": "longest_drawdown_days", "label": "Longest drawdown period", "unit": "days", "direction": "lower"},
    {"category": "Volatility & downside", "key": "annualized_volatility_pct", "label": "Annualized volatility", "unit": "percent", "direction": "lower"},
    {"category": "Volatility & downside", "key": "quarterly_volatility_pct", "label": "Quarterly volatility", "unit": "percent", "direction": "lower"},
    {"category": "Volatility & downside", "key": "ewma_volatility_pct", "label": "EWMA volatility", "unit": "percent", "direction": "lower"},
    {"category": "Volatility & downside", "key": "annualized_downside_deviation_pct", "label": "Annualized downside deviation", "unit": "percent", "direction": "lower"},
    {"category": "Risk-adjusted return", "key": "sharpe_ratio", "label": "Sharpe ratio", "unit": "ratio", "direction": "higher"},
    {"category": "Risk-adjusted return", "key": "sortino_ratio", "label": "Sortino ratio", "unit": "ratio", "direction": "higher"},
    {"category": "Risk-adjusted return", "key": "calmar_ratio", "label": "Calmar ratio", "unit": "ratio", "direction": "higher"},
    {"category": "Benchmark-relative", "key": "beta", "label": "Beta", "unit": "ratio", "direction": "neutral"},
    {"category": "Benchmark-relative", "key": "correlation", "label": "Correlation", "unit": "ratio", "direction": "neutral"},
    {"category": "Benchmark-relative", "key": "jensen_alpha_pct", "label": "Jensen alpha", "unit": "percent", "direction": "higher"},
    {"category": "Benchmark-relative", "key": "tracking_error_pct", "label": "Tracking error", "unit": "percent", "direction": "lower"},
    {"category": "Benchmark-relative", "key": "information_ratio", "label": "Information ratio", "unit": "ratio", "direction": "higher"},
    {"category": "Drawdown", "key": "max_drawdown_5d_pct", "label": "Maximum drawdown (5D)", "unit": "percent", "direction": "lower"},
    {"category": "Drawdown", "key": "max_drawdown_21d_pct", "label": "Maximum drawdown (21D)", "unit": "percent", "direction": "lower"},
    {"category": "Drawdown", "key": "max_drawdown_63d_pct", "label": "Maximum drawdown (63D)", "unit": "percent", "direction": "lower"},
    {"category": "Drawdown", "key": "max_drawdown_126d_pct", "label": "Maximum drawdown (126D)", "unit": "percent", "direction": "lower"},
    {"category": "Drawdown", "key": "max_drawdown_252d_pct", "label": "Maximum drawdown (252D)", "unit": "percent", "direction": "lower"},
)

for _method in ("historical", "parametric"):
    for _confidence in (95, 99):
        RISK_METRICS += (
            {"category": f"{_method.title()} tail risk", "key": f"{_method}_var_{_confidence}_pct", "label": f"{_method.title()} VaR ({_confidence}%)", "unit": "percent", "direction": "lower"},
            {"category": f"{_method.title()} tail risk", "key": f"{_method}_cvar_{_confidence}_pct", "label": f"{_method.title()} CVaR ({_confidence}%)", "unit": "percent", "direction": "lower"},
            {"category": f"{_method.title()} tail risk", "key": f"{_method}_var_{_confidence}_amount", "label": f"{_method.title()} VaR ({_confidence}%)", "unit": "currency", "direction": "lower"},
            {"category": f"{_method.title()} tail risk", "key": f"{_method}_cvar_{_confidence}_amount", "label": f"{_method.title()} CVaR ({_confidence}%)", "unit": "currency", "direction": "lower"},
        )


def _finite(value: Any) -> float | None:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return numeric if np.isfinite(numeric) else None


def _clean(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _clean(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clean(item) for item in value]
    if isinstance(value, tuple):
        return [_clean(item) for item in value]
    if isinstance(value, (np.floating, np.integer)):
        value = value.item()
    return _finite(value) if isinstance(value, float) else value


def _as_number(frame: pd.DataFrame, column: str) -> pd.Series:
    return pd.to_numeric(frame[column], errors="coerce").fillna(0.0)


def normalize_snapshot(portfolio: pd.DataFrame, as_of_date: str | None) -> tuple[pd.DataFrame, pd.Timestamp]:
    required = {
        "ISIN_code", "name_of_the_instrument", "quantity/faceValue",
        "market_price", "market_value", "percentage_to_net_asset", "date",
    }
    missing = sorted(required - set(portfolio.columns))
    if missing:
        raise PreTradeSimulationError(f"Portfolio snapshot is missing columns: {', '.join(missing)}.")
    frame = portfolio.copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame = frame.dropna(subset=["date", "ISIN_code"])
    if frame.empty:
        raise PreTradeSimulationError("Portfolio snapshot contains no dated positions.")
    selected_date = pd.Timestamp(as_of_date) if as_of_date else frame["date"].max()
    snapshot = frame[frame["date"] == selected_date].copy()
    if snapshot.empty:
        raise PreTradeSimulationError(f"No portfolio snapshot is available for {selected_date.date().isoformat()}.")
    snapshot["ISIN_code"] = snapshot["ISIN_code"].astype(str).str.strip().str.upper()
    for column in ("quantity/faceValue", "market_price", "market_value", "percentage_to_net_asset"):
        snapshot[column] = _as_number(snapshot, column)
    snapshot = snapshot.groupby("ISIN_code", as_index=False).agg(
        {
            "name_of_the_instrument": "first",
            "quantity/faceValue": "sum",
            "market_price": "last",
            "market_value": "sum",
            "percentage_to_net_asset": "sum",
        }
    )
    return snapshot, selected_date


def _normalize_master(master: pd.DataFrame) -> pd.DataFrame:
    needed = {"ISIN_code", "reuters_code", "security_name", "sector", "issuer"}
    missing = sorted(needed - set(master.columns))
    if missing:
        raise PreTradeSimulationError(f"Security master is missing columns: {', '.join(missing)}.")
    result = master.copy()
    result["ISIN_code"] = result["ISIN_code"].astype(str).str.strip().str.upper()
    for column in ("reuters_code", "security_name", "sector", "issuer"):
        result[column] = result[column].fillna("").astype(str).str.strip()
    return result.drop_duplicates("ISIN_code", keep="last")


def _resolve_security(security: str, master: pd.DataFrame) -> pd.Series:
    term = security.strip()
    upper_term = term.upper()
    matches = master[
        (master["ISIN_code"].str.upper() == upper_term)
        | (master["reuters_code"].str.upper() == upper_term)
        | (master["security_name"].str.casefold() == term.casefold())
    ]
    if len(matches) != 1:
        if matches.empty:
            raise PreTradeSimulationError(f"Unknown security '{security}'. Use an ISIN, Reuters code, or exact security name.")
        raise PreTradeSimulationError(f"Security '{security}' is ambiguous; use its ISIN or Reuters code.")
    return matches.iloc[0]


def _latest_price(market_prices: pd.DataFrame, isin: str, as_of: pd.Timestamp) -> float | None:
    if isin not in market_prices.columns:
        return None
    series = market_prices.loc[market_prices.index <= as_of, isin].dropna()
    return _finite(series.iloc[-1]) if not series.empty else None


def _portfolio_nav(snapshot: pd.DataFrame) -> tuple[float, float]:
    weights = snapshot["percentage_to_net_asset"].to_numpy(dtype=float)
    values = snapshot["market_value"].to_numpy(dtype=float)
    candidates = values[weights > 0] / weights[weights > 0]
    invested_value = float(values.sum())
    nav = float(np.median(candidates)) if candidates.size else invested_value
    nav = max(nav, invested_value)
    return nav, max(nav - invested_value, 0.0)


def summarize_current_snapshot(snapshot: pd.DataFrame) -> dict[str, float | int]:
    """Return the current portfolio totals needed by the pre-trade entry screen."""
    nav, cash = _portfolio_nav(snapshot)
    invested_value = float(snapshot["market_value"].sum())
    return {
        "nav_amount": nav,
        "invested_value_amount": invested_value,
        "cash_amount": cash,
        "cash_weight_pct": cash / nav * 100 if nav else 0.0,
        "positions_count": int((_as_number(snapshot, "quantity/faceValue") > 1e-9).sum()),
    }


def _position_rows(
    positions: dict[str, dict[str, Any]],
    master_by_isin: dict[str, dict[str, Any]],
    benchmark_weights: dict[str, float],
    after_nav: float,
    before_nav: float,
    before_quantities: dict[str, float],
    signed_trades: dict[str, float],
) -> list[dict[str, Any]]:
    rows = []
    for isin, position in sorted(positions.items(), key=lambda item: item[1]["market_value"], reverse=True):
        master = master_by_isin[isin]
        before_quantity = before_quantities.get(isin, 0.0)
        after_quantity = position["quantity"]
        value = position["market_value"]
        after_weight = value / after_nav if after_nav else 0.0
        before_value = before_quantity * position["reference_price"]
        before_weight = before_value / before_nav if before_nav else 0.0
        trade_quantity = signed_trades.get(isin, 0.0)
        status = "UNCHANGED"
        if before_quantity == 0 and after_quantity > 0:
            status = "ADDED"
        elif before_quantity > 0 and after_quantity == 0:
            status = "CLOSED"
        elif trade_quantity > 0:
            status = "INCREASED"
        elif trade_quantity < 0:
            status = "REDUCED"
        rows.append(
            {
                "isin": isin,
                "reuters_code": master["reuters_code"],
                "security_name": master["security_name"],
                "sector": master["sector"],
                "issuer": master["issuer"],
                "quantity_before": before_quantity,
                "trade_quantity": trade_quantity,
                "quantity_after": after_quantity,
                "reference_price": position["reference_price"],
                "market_value_before": before_value,
                "market_value_after": value,
                "market_value_change": value - before_value,
                "weight_before_pct": before_weight * 100,
                "weight_after_pct": after_weight * 100,
                "weight_change_pct": (after_weight - before_weight) * 100,
                "benchmark_weight_pct": benchmark_weights.get(isin, 0.0) * 100,
                "active_weight_before_pct": (before_weight - benchmark_weights.get(isin, 0.0)) * 100,
                "active_weight_after_pct": (after_weight - benchmark_weights.get(isin, 0.0)) * 100,
                "status": status,
            }
        )
    return rows


def _trade_impact_rows(
    resolved_trades: list[ResolvedTrade],
    holdings: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Aggregate order legs into one clear before/after impact row per security."""
    holdings_by_isin = {row["isin"]: row for row in holdings}
    grouped: dict[str, dict[str, float]] = {}
    order: list[str] = []
    for trade in resolved_trades:
        if trade.isin not in grouped:
            grouped[trade.isin] = {
                "buy_quantity": 0.0,
                "sell_quantity": 0.0,
                "purchase_cost_amount": 0.0,
                "sale_proceeds_amount": 0.0,
            }
            order.append(trade.isin)
        impact = grouped[trade.isin]
        notional = trade.quantity * trade.execution_price
        if trade.side == "BUY":
            impact["buy_quantity"] += trade.quantity
            impact["purchase_cost_amount"] += notional
        else:
            impact["sell_quantity"] += trade.quantity
            impact["sale_proceeds_amount"] += notional

    rows = []
    for isin in order:
        impact = grouped[isin]
        holding = holdings_by_isin[isin]
        buy_quantity = impact["buy_quantity"]
        sell_quantity = impact["sell_quantity"]
        if buy_quantity and sell_quantity:
            side = "MIXED"
            average_execution_price = None
        elif buy_quantity:
            side = "BUY"
            average_execution_price = impact["purchase_cost_amount"] / buy_quantity
        else:
            side = "SELL"
            average_execution_price = impact["sale_proceeds_amount"] / sell_quantity
        action = holding["status"]
        if action == "UNCHANGED" and buy_quantity and sell_quantity:
            action = "ROUND_TRIP"
        rows.append(
            {
                "isin": isin,
                "reuters_code": holding["reuters_code"],
                "security_name": holding["security_name"],
                "sector": holding["sector"],
                "side": side,
                "action": action,
                "quantity_before": holding["quantity_before"],
                "buy_quantity": buy_quantity,
                "sell_quantity": sell_quantity,
                "net_quantity_change": buy_quantity - sell_quantity,
                "quantity_after": holding["quantity_after"],
                "reference_price": holding["reference_price"],
                "average_execution_price": average_execution_price,
                "purchase_cost_amount": impact["purchase_cost_amount"],
                "sale_proceeds_amount": impact["sale_proceeds_amount"],
                "cash_change_amount": impact["sale_proceeds_amount"] - impact["purchase_cost_amount"],
                "market_value_before": holding["market_value_before"],
                "market_value_after": holding["market_value_after"],
                "market_value_change": holding["market_value_change"],
                "weight_before_pct": holding["weight_before_pct"],
                "weight_after_pct": holding["weight_after_pct"],
                "weight_change_pct": holding["weight_change_pct"],
            }
        )
    return rows


def _group_allocations(rows: list[dict[str, Any]], group_key: str) -> list[dict[str, Any]]:
    grouped: dict[str, dict[str, float]] = {}
    for row in rows:
        name = row[group_key] or "Unclassified"
        group = grouped.setdefault(name, {"before": 0.0, "after": 0.0})
        group["before"] += row["weight_before_pct"]
        group["after"] += row["weight_after_pct"]
    return [
        {
            group_key: name,
            "weight_before_pct": values["before"],
            "weight_after_pct": values["after"],
            "weight_change_pct": values["after"] - values["before"],
        }
        for name, values in sorted(grouped.items(), key=lambda item: item[1]["after"], reverse=True)
    ]


def _active_share(weights: dict[str, float], benchmark_weights: dict[str, float]) -> float:
    universe = set(weights) | set(benchmark_weights)
    return sum(abs(weights.get(isin, 0.0) - benchmark_weights.get(isin, 0.0)) for isin in universe) * 50


def _max_drawdown(returns: np.ndarray) -> float:
    if returns.size == 0:
        return 0.0
    wealth = np.cumprod(1 + returns)
    peaks = np.maximum.accumulate(np.r_[1.0, wealth])[:-1]
    return max(0.0, float(np.max(1 - wealth / peaks)))


def _longest_drawdown(returns: np.ndarray) -> int:
    wealth = np.cumprod(1 + returns)
    peak = 1.0
    current = longest = 0
    for value in wealth:
        peak = max(peak, value)
        if value < peak:
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return longest


def _ratio(numerator: float, denominator: float) -> float | None:
    if not np.isfinite(denominator) or abs(denominator) < 1e-12:
        return None
    return numerator / denominator


def _tail_risk(returns: np.ndarray, nav: float, confidence: int) -> dict[str, float]:
    tail_probability = (100 - confidence) / 100
    quantile = float(np.quantile(returns, tail_probability))
    tail = returns[returns <= quantile]
    cvar_return = float(tail.mean()) if tail.size else quantile
    historical_var = max(0.0, -quantile) * 100
    historical_cvar = max(0.0, -cvar_return) * 100
    mean = float(np.mean(returns))
    standard_deviation = float(np.std(returns, ddof=1)) if len(returns) > 1 else 0.0
    normal = NormalDist()
    z_score = normal.inv_cdf(tail_probability)
    density = normal.pdf(z_score)
    parametric_var = max(0.0, -(mean + z_score * standard_deviation)) * 100
    parametric_cvar = max(0.0, -(mean - standard_deviation * density / tail_probability)) * 100
    return {
        f"historical_var_{confidence}_pct": historical_var,
        f"historical_cvar_{confidence}_pct": historical_cvar,
        f"historical_var_{confidence}_amount": nav * historical_var / 100,
        f"historical_cvar_{confidence}_amount": nav * historical_cvar / 100,
        f"parametric_var_{confidence}_pct": parametric_var,
        f"parametric_cvar_{confidence}_pct": parametric_cvar,
        f"parametric_var_{confidence}_amount": nav * parametric_var / 100,
        f"parametric_cvar_{confidence}_amount": nav * parametric_cvar / 100,
    }


def calculate_risk_metrics(
    weights: dict[str, float],
    nav: float,
    market_prices: pd.DataFrame,
    benchmark_prices: pd.Series,
    parameters: dict[str, Any],
) -> tuple[dict[str, float | int | None], int]:
    active_weights = {isin: weight for isin, weight in weights.items() if weight > 0}
    unavailable = [isin for isin in active_weights if isin not in market_prices.columns]
    if unavailable:
        raise PreTradeSimulationError(f"Historical price data is unavailable for: {', '.join(sorted(unavailable))}.")
    prices = market_prices[list(active_weights)].sort_index().copy()
    prices["benchmark"] = benchmark_prices.reindex(prices.index)
    returns = prices.pct_change(fill_method=None).dropna(how="any")
    lookback = int(parameters.get("lookback_days", 252))
    returns = returns.tail(max(1, lookback))
    if len(returns) < 2:
        raise PreTradeSimulationError("At least three aligned market observations are required for a risk simulation.")
    portfolio_returns = returns[list(active_weights)].mul(pd.Series(active_weights), axis=1).sum(axis=1).to_numpy(dtype=float)
    benchmark_returns = returns["benchmark"].to_numpy(dtype=float)
    annual_rf = float(parameters.get("annual_risk_free_rate", 0.0))
    annual_mar = float(parameters.get("annual_mar", 0.0))
    daily_rf = (1 + annual_rf) ** (1 / 252) - 1
    daily_mar = (1 + annual_mar) ** (1 / 252) - 1
    n = len(portfolio_returns)
    volatility = float(np.std(portfolio_returns, ddof=1))
    downside = np.minimum(portfolio_returns - daily_mar, 0)
    downside_deviation = float(np.sqrt(np.mean(downside ** 2)))
    active_returns = portfolio_returns - benchmark_returns
    active_std = float(np.std(active_returns, ddof=1))
    benchmark_variance = float(np.var(benchmark_returns, ddof=1))
    covariance = float(np.cov(portfolio_returns, benchmark_returns, ddof=1)[0, 1])
    beta = _ratio(covariance, benchmark_variance)
    correlation = float(np.corrcoef(portfolio_returns, benchmark_returns)[0, 1]) if volatility and benchmark_variance else None
    annualized_return = (float(np.prod(1 + portfolio_returns)) ** (252 / n) - 1) * 100
    max_drawdown = _max_drawdown(portfolio_returns)
    gains = portfolio_returns[portfolio_returns > 0]
    losses = portfolio_returns[portfolio_returns < 0]
    metrics: dict[str, float | int | None] = {
        "annualized_return_pct": annualized_return,
        "average_daily_return_pct": float(np.mean(portfolio_returns) * 100),
        "average_positive_return_pct": float(np.mean(gains) * 100) if gains.size else None,
        "average_negative_return_pct": abs(float(np.mean(losses) * 100)) if losses.size else None,
        "gain_over_pain": _ratio(float(np.sum(gains)), abs(float(np.sum(losses)))) if losses.size else None,
        "longest_drawdown_days": _longest_drawdown(portfolio_returns),
        "annualized_volatility_pct": volatility * np.sqrt(252) * 100,
        "quarterly_volatility_pct": volatility * np.sqrt(63) * 100,
        "annualized_downside_deviation_pct": downside_deviation * np.sqrt(252) * 100,
        "sharpe_ratio": _ratio(float(np.mean(portfolio_returns - daily_rf)), volatility) * np.sqrt(252) if _ratio(float(np.mean(portfolio_returns - daily_rf)), volatility) is not None else None,
        "sortino_ratio": _ratio(float(np.mean(portfolio_returns - daily_mar)), downside_deviation) * np.sqrt(252) if _ratio(float(np.mean(portfolio_returns - daily_mar)), downside_deviation) is not None else None,
        "calmar_ratio": _ratio(annualized_return, max_drawdown * 100),
        "beta": beta,
        "correlation": correlation,
        "jensen_alpha_pct": ((float(np.mean(portfolio_returns)) * 252) - (annual_rf + (beta or 0.0) * (float(np.mean(benchmark_returns)) * 252 - annual_rf))) * 100 if beta is not None else None,
        "tracking_error_pct": active_std * np.sqrt(252) * 100,
        "information_ratio": _ratio(float(np.mean(active_returns)), active_std) * np.sqrt(252) if _ratio(float(np.mean(active_returns)), active_std) is not None else None,
    }
    lambda_ = float(parameters.get("ewma_lambda", 0.94))
    mean = portfolio_returns[0]
    variance = 0.0
    for value in portfolio_returns[1:]:
        variance = lambda_ * variance + (1 - lambda_) * (value - mean) ** 2
        mean = lambda_ * mean + (1 - lambda_) * value
    metrics["ewma_volatility_pct"] = float(np.sqrt(variance * 252) * 100)
    for window in (5, 21, 63, 126, 252):
        metrics[f"max_drawdown_{window}d_pct"] = _max_drawdown(portfolio_returns[-window:]) * 100
    for confidence in (95, 99):
        metrics.update(_tail_risk(portfolio_returns, nav, confidence))
    return _clean(metrics), n


def _comparison_rows(before: dict[str, Any], after: dict[str, Any], limits: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for metadata in RISK_METRICS:
        key = metadata["key"]
        rule = limits.get(key, {})
        before_value = before.get(key)
        after_value = after.get(key)
        rows.append(
            {
                **metadata,
                "before": before_value,
                "after": after_value,
                "change": None if before_value is None or after_value is None else after_value - before_value,
                "limit": rule.get("hard_limit"),
                "warning_limit": rule.get("warning_limit"),
                "comparison": rule.get("comparison"),
            }
        )
    return rows


def _rule_status(value: float | None, rule: dict[str, Any]) -> str:
    if value is None:
        return "INFORMATION"
    comparator = rule.get("comparison")
    hard_limit = _finite(rule.get("hard_limit"))
    warning_limit = _finite(rule.get("warning_limit"))
    if comparator not in {"<=", ">=", "between"} or hard_limit is None:
        return "INFORMATION"
    if comparator == "<=":
        if value > hard_limit:
            return "BLOCKED"
        if warning_limit is not None and value > warning_limit:
            return "REQUIRES_REVIEW"
    elif comparator == ">=":
        if value < hard_limit:
            return "BLOCKED"
        if warning_limit is not None and value < warning_limit:
            return "REQUIRES_REVIEW"
    elif comparator == "between":
        upper = _finite(rule.get("hard_upper_limit"))
        warning_upper = _finite(rule.get("warning_upper_limit"))
        if upper is None:
            return "INFORMATION"
        if value < hard_limit or value > upper:
            return "BLOCKED"
        if (warning_limit is not None and value < warning_limit) or (warning_upper is not None and value > warning_upper):
            return "REQUIRES_REVIEW"
    return "PASS"


def _mandate_checks(
    summary_before: dict[str, float],
    summary_after: dict[str, float],
    risk_before: dict[str, Any],
    risk_after: dict[str, Any],
    mandate: dict[str, Any],
    rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    values_before = {**summary_before, **risk_before}
    values_after = {**summary_after, **risk_after}
    checks = []
    risk_limits: dict[str, dict[str, Any]] = {}
    for rule in mandate.get("rules", []):
        metric = str(rule.get("metric", ""))
        if not metric:
            continue
        status = _rule_status(values_after.get(metric), rule)
        check = {
            "id": rule.get("id", metric),
            "label": rule.get("label", metric.replace("_", " ").title()),
            "group": rule.get("group", "Mandate"),
            "metric": metric,
            "before": values_before.get(metric),
            "after": values_after.get(metric),
            "change": None if values_before.get(metric) is None or values_after.get(metric) is None else values_after[metric] - values_before[metric],
            "unit": rule.get("unit", "percent"),
            "comparison": rule.get("comparison"),
            "hard_limit": rule.get("hard_limit"),
            "hard_upper_limit": rule.get("hard_upper_limit"),
            "warning_limit": rule.get("warning_limit"),
            "warning_upper_limit": rule.get("warning_upper_limit"),
            "status": status,
        }
        checks.append(check)
        if metric in risk_before:
            risk_limits[metric] = rule
    restricted = {str(item).upper() for item in mandate.get("restricted_securities", [])}
    for row in rows:
        if row["quantity_after"] > 0 and (row["isin"] in restricted or row["reuters_code"].upper() in restricted):
            checks.append(
                {
                    "id": f"restricted:{row['isin']}",
                    "label": f"Restricted security: {row['security_name']}",
                    "group": "Restrictions",
                    "metric": "restricted_security",
                    "before": row["quantity_before"],
                    "after": row["quantity_after"],
                    "change": row["trade_quantity"],
                    "unit": "quantity",
                    "comparison": "not_allowed",
                    "hard_limit": None,
                    "warning_limit": None,
                    "status": "BLOCKED",
                }
            )
    classification_rules = {"max_sector_weight_pct", "max_issuer_weight_pct"}
    if any(str(rule.get("metric")) in classification_rules for rule in mandate.get("rules", [])):
        for row in rows:
            if row["quantity_after"] <= 0:
                continue
            missing_sector = not row["sector"] or row["sector"] == "Unclassified"
            missing_issuer = not row["issuer"] or row["issuer"] == "Unclassified"
            if missing_sector or missing_issuer:
                missing_fields = ", ".join(
                    field for field, is_missing in (("sector", missing_sector), ("issuer", missing_issuer)) if is_missing
                )
                checks.append(
                    {
                        "id": f"classification:{row['isin']}",
                        "label": f"Classification required for {row['security_name']}",
                        "group": "Reference data",
                        "metric": "security_classification",
                        "before": None,
                        "after": None,
                        "change": None,
                        "unit": "text",
                        "comparison": f"missing {missing_fields}",
                        "hard_limit": None,
                        "warning_limit": None,
                        "status": "BLOCKED",
                    }
                )
    return checks, risk_limits


def simulate_pretrade(
    request: PreTradeRequest,
    portfolio: pd.DataFrame,
    market_prices: pd.DataFrame,
    benchmark_prices: pd.Series,
    security_master: pd.DataFrame,
    benchmark_weights: dict[str, float],
    mandate: dict[str, Any] | None = None,
) -> dict[str, Any]:
    mandate = {**DEFAULT_MANDATE, **(mandate or {})}
    parameters = {**DEFAULT_MANDATE["risk_parameters"], **mandate.get("risk_parameters", {})}
    snapshot, as_of = normalize_snapshot(portfolio, request.as_of_date)
    master = _normalize_master(security_master)
    snapshot_names = snapshot.set_index("ISIN_code")["name_of_the_instrument"].to_dict()
    master = pd.concat(
        [master, pd.DataFrame(
            [
                {"ISIN_code": isin, "reuters_code": isin, "security_name": str(name), "sector": "Unclassified", "issuer": isin}
                for isin, name in snapshot_names.items() if isin not in set(master["ISIN_code"])
            ]
        )],
        ignore_index=True,
    ).drop_duplicates("ISIN_code", keep="first")
    master_by_isin = master.set_index("ISIN_code").to_dict(orient="index")
    nav_before, cash_before = _portfolio_nav(snapshot)
    positions: dict[str, dict[str, Any]] = {}
    for row in snapshot.to_dict(orient="records"):
        isin = row["ISIN_code"]
        price = _finite(row["market_price"])
        if not price or price <= 0:
            price = _latest_price(market_prices, isin, as_of)
        if not price or price <= 0:
            raise PreTradeSimulationError(f"No reference price is available for {isin}.")
        positions[isin] = {
            "quantity": float(row["quantity/faceValue"]),
            "reference_price": price,
            "market_value": float(row["quantity/faceValue"]) * price,
        }
    base_positions = {isin: value.copy() for isin, value in positions.items()}
    before_quantities = {isin: position["quantity"] for isin, position in positions.items()}
    signed_trades: dict[str, float] = {}
    resolved_trades: list[ResolvedTrade] = []
    for leg in request.trades:
        resolved = _resolve_security(leg.security, master)
        isin = resolved["ISIN_code"]
        reference_price = positions.get(isin, {}).get("reference_price") or _latest_price(market_prices, isin, as_of)
        if reference_price is None or reference_price <= 0:
            raise PreTradeSimulationError(f"No reference price is available for {isin}.")
        signed_quantity = leg.quantity if leg.side == "BUY" else -leg.quantity
        signed_trades[isin] = signed_trades.get(isin, 0.0) + signed_quantity
        resolved_trades.append(
            ResolvedTrade(
                isin=isin,
                reuters_code=resolved["reuters_code"],
                security_name=resolved["security_name"],
                side=leg.side,
                quantity=leg.quantity,
                signed_quantity=signed_quantity,
                reference_price=float(reference_price),
                execution_price=float(leg.estimated_execution_price or reference_price),
            )
        )
    cash_after = cash_before
    for isin, signed_quantity in signed_trades.items():
        existing = positions.get(isin)
        if existing is None:
            price = _latest_price(market_prices, isin, as_of)
            if price is None:
                raise PreTradeSimulationError(f"No reference price is available for {isin}.")
            positions[isin] = {"quantity": 0.0, "reference_price": price, "market_value": 0.0}
            existing = positions[isin]
        after_quantity = existing["quantity"] + signed_quantity
        if after_quantity < -1e-9:
            raise PreTradeSimulationError(f"SELL quantity for {isin} exceeds the current long position.")
        matching_legs = [trade for trade in resolved_trades if trade.isin == isin]
        execution_notional = sum(trade.signed_quantity * trade.execution_price for trade in matching_legs)
        cash_after -= execution_notional
        existing["quantity"] = max(after_quantity, 0.0)
        existing["market_value"] = existing["quantity"] * existing["reference_price"]
    if cash_after < -1e-6:
        raise PreTradeSimulationError("The proposed basket requires more cash than is available in the portfolio.")
    nav_after = cash_after + sum(position["market_value"] for position in positions.values())
    if nav_after <= 0:
        raise PreTradeSimulationError("The proposed basket results in a non-positive portfolio NAV.")
    rows = _position_rows(
        positions,
        master_by_isin,
        benchmark_weights,
        nav_after,
        nav_before,
        before_quantities,
        signed_trades,
    )
    before_rows = _position_rows(
        base_positions,
        master_by_isin,
        benchmark_weights,
        nav_before,
        nav_before,
        before_quantities,
        {},
    )
    before_weights = {row["isin"]: row["weight_after_pct"] / 100 for row in before_rows}
    after_weights = {row["isin"]: row["weight_after_pct"] / 100 for row in rows}
    risk_before, observations = calculate_risk_metrics(before_weights, nav_before, market_prices, benchmark_prices, parameters)
    risk_after, after_observations = calculate_risk_metrics(after_weights, nav_after, market_prices, benchmark_prices, parameters)
    if observations != after_observations:
        raise PreTradeSimulationError("Before and after calculations did not use the same aligned history.")
    sector_rows = _group_allocations(rows, "sector")
    issuer_rows = _group_allocations(rows, "issuer")
    summary_before = {
        "nav_amount": nav_before,
        "cash_amount": cash_before,
        "cash_weight_pct": cash_before / nav_before * 100 if nav_before else 0.0,
        "invested_exposure_pct": (nav_before - cash_before) / nav_before * 100 if nav_before else 0.0,
        "max_single_name_weight_pct": max((row["weight_before_pct"] for row in rows), default=0.0),
        "max_sector_weight_pct": max((row["weight_before_pct"] for row in _group_allocations(before_rows, "sector")), default=0.0),
        "max_issuer_weight_pct": max((row["weight_before_pct"] for row in _group_allocations(before_rows, "issuer")), default=0.0),
        "active_share_pct": _active_share(before_weights, benchmark_weights),
    }
    summary_after = {
        "nav_amount": nav_after,
        "cash_amount": cash_after,
        "cash_weight_pct": cash_after / nav_after * 100,
        "invested_exposure_pct": (nav_after - cash_after) / nav_after * 100,
        "max_single_name_weight_pct": max((row["weight_after_pct"] for row in rows), default=0.0),
        "max_sector_weight_pct": max((row["weight_after_pct"] for row in sector_rows), default=0.0),
        "max_issuer_weight_pct": max((row["weight_after_pct"] for row in issuer_rows), default=0.0),
        "active_share_pct": _active_share(after_weights, benchmark_weights),
    }
    purchase_cost = sum(
        trade.quantity * trade.execution_price
        for trade in resolved_trades
        if trade.side == "BUY"
    )
    sale_proceeds = sum(
        trade.quantity * trade.execution_price
        for trade in resolved_trades
        if trade.side == "SELL"
    )
    invested_before = sum(position["market_value"] for position in base_positions.values())
    invested_after = sum(position["market_value"] for position in positions.values())
    positions_before = sum(position["quantity"] > 1e-9 for position in base_positions.values())
    positions_after = sum(position["quantity"] > 1e-9 for position in positions.values())
    portfolio_impact = {
        "current": {
            "nav_amount": nav_before,
            "invested_value_amount": invested_before,
            "cash_amount": cash_before,
            "cash_weight_pct": summary_before["cash_weight_pct"],
            "positions_count": positions_before,
        },
        "simulated": {
            "nav_amount": nav_after,
            "invested_value_amount": invested_after,
            "cash_amount": cash_after,
            "cash_weight_pct": summary_after["cash_weight_pct"],
            "positions_count": positions_after,
        },
        "change": {
            "nav_amount": nav_after - nav_before,
            "invested_value_amount": invested_after - invested_before,
            "cash_amount": cash_after - cash_before,
            "cash_weight_pct": summary_after["cash_weight_pct"] - summary_before["cash_weight_pct"],
            "positions_count": positions_after - positions_before,
        },
    }
    cash_impact = {
        "cash_before": cash_before,
        "purchase_cost_amount": purchase_cost,
        "sale_proceeds_amount": sale_proceeds,
        "net_cash_change_amount": sale_proceeds - purchase_cost,
        "cash_after": cash_after,
        "cash_weight_before_pct": summary_before["cash_weight_pct"],
        "cash_weight_after_pct": summary_after["cash_weight_pct"],
        "cash_weight_change_pct": summary_after["cash_weight_pct"] - summary_before["cash_weight_pct"],
    }
    trade_impacts = _trade_impact_rows(resolved_trades, rows)
    checks, risk_limits = _mandate_checks(summary_before, summary_after, risk_before, risk_after, mandate, rows)
    statuses = {check["status"] for check in checks}
    overall = "BLOCKED" if "BLOCKED" in statuses else "REQUIRES_REVIEW" if "REQUIRES_REVIEW" in statuses else "PASS"
    exposure_rows = [
        {"label": "NAV", "metric": "nav_amount", "unit": "currency"},
        {"label": "Cash", "metric": "cash_amount", "unit": "currency"},
        {"label": "Cash weight", "metric": "cash_weight_pct", "unit": "percent"},
        {"label": "Invested exposure", "metric": "invested_exposure_pct", "unit": "percent"},
        {"label": "Largest single-name weight", "metric": "max_single_name_weight_pct", "unit": "percent"},
        {"label": "Largest sector weight", "metric": "max_sector_weight_pct", "unit": "percent"},
        {"label": "Largest issuer weight", "metric": "max_issuer_weight_pct", "unit": "percent"},
        {"label": "Active share", "metric": "active_share_pct", "unit": "percent"},
    ]
    return _clean(
        {
            "wallet_id": None,
            "as_of_date": as_of.date().isoformat(),
            "mandate": {"id": mandate.get("id"), "version": mandate.get("version")},
            "risk_observations": observations,
            "overall_status": overall,
            "status_counts": {
                "blocked": sum(check["status"] == "BLOCKED" for check in checks),
                "warnings": sum(check["status"] == "REQUIRES_REVIEW" for check in checks),
                "passed": sum(check["status"] == "PASS" for check in checks),
            },
            "resolved_trades": [
                {
                    **trade.__dict__,
                    "notional_amount": trade.quantity * trade.execution_price,
                    "cash_change_amount": -trade.signed_quantity * trade.execution_price,
                }
                for trade in resolved_trades
            ],
            "portfolio_impact": portfolio_impact,
            "cash_impact": cash_impact,
            "trade_impacts": trade_impacts,
            "holdings": rows,
            "sector_allocations": sector_rows,
            "issuer_allocations": issuer_rows,
            "exposure_comparison": [
                {
                    **item,
                    "before": summary_before[item["metric"]],
                    "after": summary_after[item["metric"]],
                    "change": summary_after[item["metric"]] - summary_before[item["metric"]],
                }
                for item in exposure_rows
            ],
            "risk_comparison": _comparison_rows(risk_before, risk_after, risk_limits),
            "mandate_checks": checks,
        }
    )
