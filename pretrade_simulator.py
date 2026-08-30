"""Calculate a before/after portfolio view for a proposed basket of trades.

Validation is intentionally kept in two obvious places:

* Pydantic validates the small HTTP request shape below.
* The simulation functions raise ``PreTradeSimulationError`` when portfolio or
  market data cannot support the requested trade.

The module does not place orders or change any portfolio data.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, field_validator


class PreTradeSimulationError(ValueError):
    """A request cannot be simulated from the approved inputs."""


class TradeLeg(BaseModel):
    """One proposed buy or sell order supplied to the simulation endpoint."""

    security: str
    side: Literal["BUY", "SELL"]
    quantity: float = Field(gt=0, allow_inf_nan=False)
    estimated_execution_price: float | None = Field(default=None, gt=0, allow_inf_nan=False)

    @field_validator("security")
    @classmethod
    def strip_security(cls, value: str) -> str:
        """Trim a security identifier and reject identifiers containing only spaces."""
        value = value.strip()
        if not value:
            raise ValueError("security must not be empty")
        return value


class PreTradeRequest(BaseModel):
    """A non-empty trade basket and an optional portfolio snapshot date."""

    as_of_date: date | None = None
    trades: list[TradeLeg] = Field(min_length=1)


@dataclass(frozen=True)
class ResolvedTrade:
    """A trade leg after its security and execution assumptions are resolved."""

    isin: str
    reuters_code: str
    security_name: str
    side: str
    quantity: float
    signed_quantity: float
    reference_price: float
    execution_price: float


def _finite(value: Any) -> float | None:
    """Convert a value to a finite float, returning ``None`` when that is impossible."""
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    return numeric if np.isfinite(numeric) else None


def _clean(value: Any) -> Any:
    """Recursively convert NumPy values and non-finite floats to JSON-safe values."""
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
    """Convert a DataFrame column to numbers and replace invalid cells with zero."""
    return pd.to_numeric(frame[column], errors="coerce").fillna(0.0)


def normalize_snapshot(portfolio: pd.DataFrame, as_of_date: date | str | None) -> tuple[pd.DataFrame, pd.Timestamp]:
    """Select and normalize one dated portfolio snapshot.

    The latest date is used when ``as_of_date`` is omitted. Duplicate rows for
    the same ISIN are combined, numeric fields are cleaned, and malformed input
    raises ``PreTradeSimulationError`` with a user-facing explanation.

    Returns:
        A one-row-per-ISIN DataFrame and the selected pandas timestamp.
    """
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

    try:
        selected_date = pd.Timestamp(as_of_date) if as_of_date else frame["date"].max()
    except (TypeError, ValueError) as exc:
        raise PreTradeSimulationError(f"Invalid as_of_date: {as_of_date}.") from exc

    snapshot = frame[frame["date"] == selected_date].copy()
    if snapshot.empty:
        raise PreTradeSimulationError(f"No portfolio snapshot is available for {selected_date.date().isoformat()}.")
    snapshot["ISIN_code"] = snapshot["ISIN_code"].astype(str).str.strip().str.upper()
    if (snapshot["ISIN_code"] == "").any():
        raise PreTradeSimulationError("Portfolio snapshot contains a blank ISIN.")

    required_numeric = ("quantity/faceValue", "market_value", "percentage_to_net_asset")
    for column in required_numeric:
        numeric = pd.to_numeric(snapshot[column], errors="coerce")
        if numeric.isna().any() or not np.isfinite(numeric.to_numpy(dtype=float)).all():
            raise PreTradeSimulationError(f"Portfolio snapshot contains an invalid {column} value.")
        snapshot[column] = numeric.astype(float)

    market_prices = pd.to_numeric(snapshot["market_price"], errors="coerce")
    snapshot["market_price"] = market_prices.where(np.isfinite(market_prices), 0.0).fillna(0.0)

    if (snapshot["quantity/faceValue"] < 0).any():
        raise PreTradeSimulationError("Portfolio snapshot contains a negative position quantity.")
    if (snapshot["market_value"] < 0).any():
        raise PreTradeSimulationError("Portfolio snapshot contains a negative market value.")
    if (snapshot["percentage_to_net_asset"] < 0).any():
        raise PreTradeSimulationError("Portfolio snapshot contains a negative portfolio weight.")

    # Custody extracts can contain multiple lots for one security. Aggregate
    # those lots before building the position dictionary so no quantity or
    # value is silently overwritten.
    snapshot["_lot_count"] = 1
    snapshot = snapshot.groupby("ISIN_code", as_index=False, sort=False).agg(
        {
            "name_of_the_instrument": "first",
            "quantity/faceValue": "sum",
            "market_price": "last",
            "market_value": "sum",
            "percentage_to_net_asset": "sum",
            "_lot_count": "sum",
        }
    )
    duplicate_with_value = (
        (snapshot["_lot_count"] > 1)
        & (snapshot["quantity/faceValue"] > 0)
        & (snapshot["market_value"] > 0)
    )
    snapshot.loc[duplicate_with_value, "market_price"] = (
        snapshot.loc[duplicate_with_value, "market_value"]
        / snapshot.loc[duplicate_with_value, "quantity/faceValue"]
    )
    snapshot = snapshot.drop(columns="_lot_count")
    return snapshot, selected_date


def _normalize_master(master: pd.DataFrame) -> pd.DataFrame:
    """Validate and standardize security-master fields used for trade resolution."""
    needed = {"ISIN_code", "reuters_code", "security_name", "sector", "issuer"}
    missing = sorted(needed - set(master.columns))
    if missing:
        raise PreTradeSimulationError(f"Security master is missing columns: {', '.join(missing)}.")
    result = master.copy()
    result["ISIN_code"] = result["ISIN_code"].astype(str).str.strip().str.upper()
    for column in ("reuters_code", "security_name", "sector", "issuer"):
        result[column] = result[column].fillna("").astype(str).str.strip()
    result["code"] = result["reuters_code"].str.upper().str.removesuffix(".CA")
    return result.drop_duplicates("ISIN_code", keep="last")


def _resolve_security(security: str, master: pd.DataFrame) -> pd.Series:
    """Find exactly one tradeable security by ISIN, full ticker, short code, or name."""
    term = security.strip()
    normalized = term.upper()
    code = normalized.removesuffix(".CA")
    matches = master[
        (master["ISIN_code"] == normalized)
        | (master["reuters_code"].str.upper() == normalized)
        | (master["code"] == code)
        | (master["security_name"].str.casefold() == term.casefold())
    ]

    if matches.empty:
        raise PreTradeSimulationError(f"Unknown security '{security}'. Use an ISIN or EGX code.")
    if len(matches) > 1:
        raise PreTradeSimulationError(f"Security '{security}' is ambiguous; use its ISIN or full EGX code.")
    return matches.iloc[0]


def _latest_price(market_prices: pd.DataFrame, isin: str, as_of: pd.Timestamp) -> float | None:
    """Return the latest usable price for an ISIN on or before the snapshot date."""
    if isin not in market_prices.columns:
        return None
    dates = pd.to_datetime(market_prices.index, errors="coerce")
    prices = pd.to_numeric(market_prices[isin], errors="coerce")
    valid = pd.DataFrame({"date": dates, "price": prices}).dropna()
    valid = valid.loc[
        (valid["date"] <= as_of)
        & np.isfinite(valid["price"])
        & (valid["price"] > 0)
    ]
    if valid.empty:
        return None
    return float(valid.sort_values("date").iloc[-1]["price"])


def _require_price(isin: str, price: float | None) -> float:
    """Return a positive reference price or stop the simulation with a clear error."""
    if price is None or price <= 0:
        raise PreTradeSimulationError(f"No reference price is available for {isin}.")
    return float(price)


def _starting_positions(
    snapshot: pd.DataFrame, market_prices: pd.DataFrame, as_of: pd.Timestamp
) -> dict[str, dict[str, float]]:
    """Convert snapshot rows into mutable positions valued at reference prices.

    A positive snapshot market price is preferred. Historical market data is
    used only when the snapshot price is missing or invalid.
    """
    positions = {}
    for row in snapshot.to_dict(orient="records"):
        isin = row["ISIN_code"]
        price = _finite(row["market_price"])
        if price is None or price <= 0:
            price = _latest_price(market_prices, isin, as_of)
        price = _require_price(isin, price)
        quantity = float(row["quantity/faceValue"])
        market_value = quantity * price
        reported_market_value = float(row["market_value"])
        if not np.isclose(market_value, reported_market_value, rtol=1e-3, atol=0.01):
            raise PreTradeSimulationError(
                f"Position quantity and price do not reconcile to market value for {isin}."
            )
        positions[isin] = {
            "quantity": quantity,
            "reference_price": price,
            "market_value": market_value,
        }
    return positions


def _resolve_trades(
    trades: list[TradeLeg],
    master: pd.DataFrame,
    positions: dict[str, dict[str, float]],
    market_prices: pd.DataFrame,
    as_of: pd.Timestamp,
) -> tuple[list[ResolvedTrade], dict[str, float]]:
    """Resolve request legs and aggregate their signed quantities by ISIN.

    Each leg receives a reference price and an execution price. Buys have a
    positive signed quantity and sells have a negative signed quantity.
    """
    resolved_trades = []
    signed_trades = {}

    for leg in trades:
        security = _resolve_security(leg.security, master)
        isin = security["ISIN_code"]
        price = positions.get(isin, {}).get("reference_price")
        if price is None:
            price = _latest_price(market_prices, isin, as_of)
        price = _require_price(isin, price)

        signed_quantity = leg.quantity if leg.side == "BUY" else -leg.quantity
        signed_trades[isin] = signed_trades.get(isin, 0.0) + signed_quantity
        resolved_trades.append(
            ResolvedTrade(
                isin=isin,
                reuters_code=security["reuters_code"],
                security_name=security["security_name"],
                side=leg.side,
                quantity=leg.quantity,
                signed_quantity=signed_quantity,
                reference_price=price,
                execution_price=float(leg.estimated_execution_price or price),
            )
        )
    return resolved_trades, signed_trades


def _apply_trades(
    positions: dict[str, dict[str, float]],
    trades: list[ResolvedTrade],
    signed_trades: dict[str, float],
    cash: float,
) -> tuple[float, float]:
    """Apply the resolved basket to positions and cash, then return cash and NAV.

    Orders are evaluated as one basket. The function blocks short positions,
    spending beyond available cash, and a non-positive resulting portfolio NAV.
    Position values use reference prices while cash uses execution prices, so
    execution slippage correctly changes simulated NAV.
    """
    reference_prices = {trade.isin: trade.reference_price for trade in trades}

    # First validate and update quantities at the basket level.
    for isin, signed_quantity in signed_trades.items():
        position = positions.setdefault(
            isin, {"quantity": 0.0, "reference_price": reference_prices[isin], "market_value": 0.0}
        )
        quantity = position["quantity"] + signed_quantity
        if quantity < -1e-9:
            raise PreTradeSimulationError(f"SELL quantity for {isin} exceeds the current long position.")
        position["quantity"] = max(quantity, 0.0)
        position["market_value"] = position["quantity"] * position["reference_price"]

    # Then apply the execution-price cash movement once per submitted leg.
    for trade in trades:
        cash -= trade.signed_quantity * trade.execution_price

    if cash < -1e-6:
        raise PreTradeSimulationError("The proposed basket requires more cash than is available in the portfolio.")
    cash = max(cash, 0.0)

    nav = cash + sum(position["market_value"] for position in positions.values())
    if nav <= 0:
        raise PreTradeSimulationError("The proposed basket results in a non-positive portfolio NAV.")
    return cash, nav


def _portfolio_nav(snapshot: pd.DataFrame, invested_value: float | None = None) -> tuple[float, float]:
    """Infer total NAV and cash from aggregate invested value and weights.

    Portfolio weights are commonly rounded row by row. Using the aggregate
    identity ``invested value / invested weight`` lets those rounding errors
    offset each other and avoids manufacturing cash in a fully invested
    portfolio. Small totals above 100% are treated as rounding; materially
    leveraged starting portfolios are rejected because this simulator does not
    model borrowing.
    """
    weights = snapshot["percentage_to_net_asset"].to_numpy(dtype=float)
    invested_value = (
        float(snapshot["market_value"].sum())
        if invested_value is None
        else float(invested_value)
    )
    invested_weight = float(weights.sum())

    if invested_value < 0 or not np.isfinite(invested_value):
        raise PreTradeSimulationError("Portfolio invested value must be a finite non-negative amount.")
    if invested_weight < 0 or not np.isfinite(invested_weight):
        raise PreTradeSimulationError("Portfolio invested weight must be finite and non-negative.")
    if invested_weight > 1.005:
        raise PreTradeSimulationError(
            "Portfolio weights exceed 100%; leveraged starting portfolios are not supported."
        )
    if invested_weight <= 1e-12:
        return invested_value, 0.0

    effective_weight = min(invested_weight, 1.0)
    nav = invested_value / effective_weight
    return nav, max(nav - invested_value, 0.0)


def _portfolio_totals(positions: dict[str, dict[str, float]], nav: float, cash: float) -> dict[str, float | int]:
    """Summarize NAV, invested value, cash, cash weight, and open-position count."""
    return {
        "nav_amount": nav,
        "invested_value_amount": sum(position["market_value"] for position in positions.values()),
        "cash_amount": cash,
        "cash_weight_pct": cash / nav * 100 if nav else 0.0,
        "positions_count": sum(position["quantity"] > 1e-9 for position in positions.values()),
    }


def summarize_current_snapshot(snapshot: pd.DataFrame) -> dict[str, float | int]:
    """Summarize a normalized current snapshot for the pre-trade entry screen."""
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
    """Create the detailed before/after row for every simulated position.

    The output includes quantities, values, portfolio and benchmark weights,
    active weights, classification, and an ADDED/INCREASED/REDUCED/CLOSED status.
    """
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
    """Aggregate submitted legs into one execution-impact row per security.

    Separate buy and sell totals are retained so multiple or mixed-side legs
    reconcile exactly to the basket's cash bridge.
    """
    holdings_by_isin = {row["isin"]: row for row in holdings}
    grouped: dict[str, dict[str, float]] = {}

    for trade in resolved_trades:
        if trade.isin not in grouped:
            grouped[trade.isin] = {
                "buy_quantity": 0.0,
                "sell_quantity": 0.0,
                "purchase_cost_amount": 0.0,
                "sale_proceeds_amount": 0.0,
            }

        impact = grouped[trade.isin]
        if trade.side == "BUY":
            impact["buy_quantity"] += trade.quantity
            impact["purchase_cost_amount"] += trade.quantity * trade.execution_price
        else:
            impact["sell_quantity"] += trade.quantity
            impact["sale_proceeds_amount"] += trade.quantity * trade.execution_price

    rows = []
    for isin, impact in grouped.items():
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
        if action == "UNCHANGED" and side == "MIXED":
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


def _sector_allocations(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate holdings by sector and rank them by absolute weight change."""
    totals: dict[str, dict[str, float]] = {}
    for row in rows:
        sector = str(row.get("sector") or "Unclassified").strip() or "Unclassified"
        allocation = totals.setdefault(
            sector,
            {
                "weight_before_pct": 0.0,
                "weight_after_pct": 0.0,
            },
        )
        allocation["weight_before_pct"] += float(row["weight_before_pct"])
        allocation["weight_after_pct"] += float(row["weight_after_pct"])

    allocations = [
        {
            "sector": sector,
            **allocation,
            "weight_change_pct": allocation["weight_after_pct"] - allocation["weight_before_pct"],
        }
        for sector, allocation in totals.items()
    ]
    return sorted(
        allocations,
        key=lambda item: (
            -abs(item["weight_change_pct"]),
            -item["weight_after_pct"],
            item["sector"].casefold(),
        ),
    )


def _stock_allocations(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return each holding's before/after allocation, ranked by weight change."""
    return [
        {
            "isin": row["isin"],
            "reuters_code": row["reuters_code"],
            "security_name": row["security_name"],
            "sector": row["sector"],
            "weight_before_pct": row["weight_before_pct"],
            "weight_after_pct": row["weight_after_pct"],
            "weight_change_pct": row["weight_change_pct"],
        }
        for row in sorted(
            rows,
            key=lambda item: (
                -abs(item["weight_change_pct"]),
                -item["weight_after_pct"],
                str(item["reuters_code"]).casefold(),
                item["isin"],
            ),
        )
    ]


def _portfolio_summary(
    rows: list[dict[str, Any]], nav: float, cash: float,
    weights: dict[str, float], benchmark_weights: dict[str, float],
) -> dict[str, float]:
    """Calculate the exposure metrics shown in the before/after comparison."""
    return {
        "nav_amount": nav,
        "cash_amount": cash,
        "cash_weight_pct": cash / nav * 100 if nav else 0.0,
        "invested_exposure_pct": (nav - cash) / nav * 100 if nav else 0.0,
        "max_single_name_weight_pct": max((row["weight_after_pct"] for row in rows), default=0.0),
        "active_share_pct": _active_share(
            weights,
            benchmark_weights,
            cash / nav if nav else 0.0,
        ),
    }


def _active_share(
    weights: dict[str, float], benchmark_weights: dict[str, float], cash_weight: float = 0.0
) -> float:
    """Calculate active share, including cash as an off-benchmark holding."""
    universe = set(weights) | set(benchmark_weights)
    security_difference = sum(
        abs(weights.get(isin, 0.0) - benchmark_weights.get(isin, 0.0))
        for isin in universe
    )
    return (security_difference + abs(cash_weight)) * 50


def simulate_pretrade(
    request: PreTradeRequest,
    portfolio: pd.DataFrame,
    market_prices: pd.DataFrame,
    security_master: pd.DataFrame,
    benchmark_weights: dict[str, float],
) -> dict[str, Any]:
    """Run the complete read-only pre-trade simulation.

    The function selects the portfolio snapshot, resolves the trade basket,
    applies quantities and cash, rebuilds holdings and allocations, and returns
    the JSON-ready before/after response consumed by the API and UI. It never
    evaluates policy, writes portfolio data, or sends an order.
    """
    # 1. Prepare the portfolio and the security lookup.
    snapshot, as_of = normalize_snapshot(portfolio, request.as_of_date)
    master = _normalize_master(security_master)
    if "has_historical_price" in master:
        tradeable_master = master.loc[master["has_historical_price"].fillna(False).astype(bool)].copy()
    else:
        tradeable_master = master
    if tradeable_master.empty:
        raise PreTradeSimulationError("No tradeable security has historical price data.")

    master_records = master.to_dict(orient="records")
    known_isins = set(master["ISIN_code"])
    for row in snapshot.to_dict(orient="records"):
        isin = row["ISIN_code"]
        if isin not in known_isins:
            master_records.append(
                {
                    "ISIN_code": isin,
                    "reuters_code": "",
                    "security_name": row["name_of_the_instrument"],
                    "sector": "Unclassified",
                    "issuer": isin,
                    "code": "",
                }
            )
    master_by_isin = {row["ISIN_code"]: row for row in master_records}

    # 2. Resolve and apply the proposed basket.
    positions = _starting_positions(snapshot, market_prices, as_of)
    base_positions = {isin: value.copy() for isin, value in positions.items()}
    invested_value_before = sum(position["market_value"] for position in base_positions.values())
    nav_before, cash_before = _portfolio_nav(snapshot, invested_value_before)
    before_quantities = {isin: position["quantity"] for isin, position in positions.items()}
    resolved_trades, signed_trades = _resolve_trades(
        request.trades, tradeable_master, positions, market_prices, as_of
    )
    cash_after, nav_after = _apply_trades(positions, resolved_trades, signed_trades, cash_before)

    # 3. Build the before/after position and allocation views.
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

    summary_before = _portfolio_summary(before_rows, nav_before, cash_before, before_weights, benchmark_weights)
    summary_after = _portfolio_summary(rows, nav_after, cash_after, after_weights, benchmark_weights)

    purchase_cost = sum(
        trade.quantity * trade.execution_price for trade in resolved_trades if trade.side == "BUY"
    )
    sale_proceeds = sum(
        trade.quantity * trade.execution_price for trade in resolved_trades if trade.side == "SELL"
    )
    current = _portfolio_totals(base_positions, nav_before, cash_before)
    simulated = _portfolio_totals(positions, nav_after, cash_after)
    portfolio_impact = {
        "current": current,
        "simulated": simulated,
        "change": {key: simulated[key] - value for key, value in current.items()},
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

    # 4. Return factual before/after results without policy decisions.
    trade_impacts = _trade_impact_rows(resolved_trades, rows)
    exposure_rows = [
        {"label": "NAV", "metric": "nav_amount", "unit": "currency"},
        {"label": "Cash", "metric": "cash_amount", "unit": "currency"},
        {"label": "Cash weight", "metric": "cash_weight_pct", "unit": "percent"},
        {"label": "Invested exposure", "metric": "invested_exposure_pct", "unit": "percent"},
        {"label": "Top holding concentration", "metric": "max_single_name_weight_pct", "unit": "percent"},
        {"label": "Active share", "metric": "active_share_pct", "unit": "percent"},
    ]
    return _clean(
        {
            "wallet_id": None,
            "as_of_date": as_of.date().isoformat(),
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
            "sector_allocations": _sector_allocations(rows),
            "stock_allocations": _stock_allocations(rows),
            "exposure_comparison": [
                {
                    **item,
                    "before": summary_before[item["metric"]],
                    "after": summary_after[item["metric"]],
                    "change": summary_after[item["metric"]] - summary_before[item["metric"]],
                }
                for item in exposure_rows
            ],
        }
    )
