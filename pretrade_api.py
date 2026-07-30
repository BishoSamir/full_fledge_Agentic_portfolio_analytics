"""FastAPI integration and source adapters for the isolated pre-trade simulator."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import APIRouter, HTTPException

from pretrade_simulator import (
    DEFAULT_MANDATE,
    PreTradeRequest,
    PreTradeSimulationError,
    normalize_snapshot,
    simulate_pretrade,
    summarize_current_snapshot,
)


BASE_DIR = Path(__file__).resolve().parent
ADVANCED_ANALYTICS_DIR = BASE_DIR / "advanced_analytics"
PORTFOLIO_ROOT = ADVANCED_ANALYTICS_DIR
BENCHMARK_WEIGHTS_PATH = ADVANCED_ANALYTICS_DIR / "EGX_Index" / "EGX30.csv"
BENCHMARK_HISTORY_PATH = ADVANCED_ANALYTICS_DIR / "EGX_Index" / "EGX 30 Historical Data_sample.csv"
OHLCV_DIR = ADVANCED_ANALYTICS_DIR / "EGX_Historical_Data"
MANDATES_PATH = BASE_DIR / "data" / "pretrade_mandates.json"
SECURITY_METADATA_PATH = BASE_DIR / "data" / "security_master.json"
WALLET_IDS = ("MASR41", "MASR54", "MASR73", "MISR50")

router = APIRouter(tags=["pre-trade"])


def _read_portfolio(wallet_id: str) -> pd.DataFrame:
    path = PORTFOLIO_ROOT / wallet_id / "portfolio_data.csv"
    if not path.is_file():
        raise PreTradeSimulationError(f"Portfolio input is unavailable for {wallet_id}.")
    return pd.read_csv(path)


def _metadata_overrides() -> dict[str, dict[str, str]]:
    if not SECURITY_METADATA_PATH.is_file():
        return {}
    with SECURITY_METADATA_PATH.open("r", encoding="utf-8") as source:
        payload = json.load(source)
    records = payload.get("securities", payload) if isinstance(payload, dict) else payload
    if not isinstance(records, list):
        return {}
    return {
        str(record.get("ISIN_code", "")).upper(): {
            "reuters_code": str(record.get("reuters_code", "")),
            "security_name": str(record.get("security_name", "")),
            "sector": str(record.get("sector", "Unclassified")),
            "issuer": str(record.get("issuer", record.get("ISIN_code", ""))),
        }
        for record in records
        if isinstance(record, dict) and record.get("ISIN_code")
    }


def _load_security_master() -> pd.DataFrame:
    if not BENCHMARK_WEIGHTS_PATH.is_file():
        raise PreTradeSimulationError("The EGX30 security reference is unavailable.")
    source = pd.read_csv(BENCHMARK_WEIGHTS_PATH)
    if len(source.columns) < 3:
        raise PreTradeSimulationError("The EGX30 security reference has an unexpected schema.")
    isin_column, reuters_column, name_column = source.columns[:3]
    overrides = _metadata_overrides()
    records = []
    for row in source.to_dict(orient="records"):
        isin = str(row.get(isin_column, "")).strip().upper()
        if not isin:
            continue
        override = overrides.get(isin, {})
        records.append(
            {
                "ISIN_code": isin,
                "reuters_code": override.get("reuters_code") or str(row.get(reuters_column, "")).strip(),
                "security_name": override.get("security_name") or str(row.get(name_column, "")).strip(),
                "sector": override.get("sector") or "Unclassified",
                "issuer": override.get("issuer") or isin,
            }
        )
    return pd.DataFrame(records)


def _load_benchmark_weights() -> dict[str, float]:
    source = pd.read_csv(BENCHMARK_WEIGHTS_PATH)
    if len(source.columns) < 4:
        return {}
    isin_column = source.columns[0]
    weight_column = source.columns[3]
    weights = {}
    for row in source.to_dict(orient="records"):
        try:
            weights[str(row[isin_column]).strip().upper()] = float(row[weight_column]) / 100
        except (TypeError, ValueError):
            continue
    return weights


def _load_security_ohlcv(master: pd.DataFrame, portfolio: pd.DataFrame) -> pd.DataFrame:
    ticker_to_isin = {
        str(row.reuters_code).strip().upper(): str(row.ISIN_code).strip().upper()
        for row in master.itertuples(index=False)
        if str(row.reuters_code).strip()
    }
    series_by_isin: dict[str, pd.Series] = {}
    for path in OHLCV_DIR.glob("*.csv"):
        ticker = path.stem.upper()
        isin = ticker_to_isin.get(ticker)
        if not isin:
            continue
        try:
            source = pd.read_csv(path)
            if len(source) and not str(source.iloc[0, 0]).strip():
                source = pd.read_csv(path, skiprows=[1])
            date_column = next((column for column in source.columns if str(column).strip().lower() == "date"), None)
            close_column = next((column for column in source.columns if str(column).strip().lower() == "close"), None)
            if not date_column or not close_column:
                continue
            dates = pd.to_datetime(source[date_column], errors="coerce")
            closes = pd.to_numeric(source[close_column], errors="coerce")
            history = pd.Series(closes.to_numpy(), index=dates, name=isin).dropna()
            history = history[~history.index.duplicated(keep="last")]
            if not history.empty:
                series_by_isin[isin] = history
        except (OSError, pd.errors.ParserError):
            continue
    # Portfolio snapshots provide a valid fallback history for an existing
    # holding whose Reuters OHLCV file has not yet been delivered.
    history = portfolio.copy()
    if {"ISIN_code", "date", "market_price"}.issubset(history.columns):
        history["ISIN_code"] = history["ISIN_code"].astype(str).str.strip().str.upper()
        history["date"] = pd.to_datetime(history["date"], errors="coerce")
        history["market_price"] = pd.to_numeric(history["market_price"], errors="coerce")
        for isin, group in history.dropna(subset=["date", "market_price"]).groupby("ISIN_code"):
            fallback = pd.Series(group["market_price"].to_numpy(), index=group["date"], name=isin)
            existing = series_by_isin.get(isin)
            series_by_isin[isin] = fallback if existing is None else existing.combine_first(fallback)
    if not series_by_isin:
        raise PreTradeSimulationError("No security OHLCV or portfolio price history is available.")
    market = pd.concat(series_by_isin.values(), axis=1).sort_index()
    return market.loc[:, ~market.columns.duplicated()]


def _load_benchmark_history() -> pd.Series:
    if not BENCHMARK_HISTORY_PATH.is_file():
        raise PreTradeSimulationError("The EGX30 benchmark history is unavailable.")
    source = pd.read_csv(BENCHMARK_HISTORY_PATH)
    if len(source.columns) < 2:
        raise PreTradeSimulationError("The EGX30 benchmark history has an unexpected schema.")
    date_column = source.columns[0]
    price_column = source.columns[1]
    dates = pd.to_datetime(source[date_column], format="%m/%d/%Y", errors="coerce")
    prices = pd.to_numeric(source[price_column].astype(str).str.replace(",", "", regex=False), errors="coerce")
    result = pd.Series(prices.to_numpy(), index=dates, name="benchmark").dropna().sort_index()
    return result[~result.index.duplicated(keep="last")]


def _load_mandate(wallet_id: str) -> dict[str, Any]:
    if not MANDATES_PATH.is_file():
        return {**DEFAULT_MANDATE, "id": f"{wallet_id}-default-pretrade-mandate"}
    with MANDATES_PATH.open("r", encoding="utf-8") as source:
        payload = json.load(source)
    if not isinstance(payload, dict):
        raise PreTradeSimulationError("Pre-trade mandate configuration must be a JSON object.")
    by_wallet = payload.get("wallets", payload)
    mandate = by_wallet.get(wallet_id) or by_wallet.get("default")
    if not isinstance(mandate, dict):
        raise PreTradeSimulationError(f"No pre-trade mandate is configured for {wallet_id}.")
    return {**DEFAULT_MANDATE, **mandate}


def run_simulation(wallet_id: str, request: PreTradeRequest) -> dict[str, Any]:
    portfolio = _read_portfolio(wallet_id)
    master = _load_security_master()
    market_prices = _load_security_ohlcv(master, portfolio)
    result = simulate_pretrade(
        request=request,
        portfolio=portfolio,
        market_prices=market_prices,
        benchmark_prices=_load_benchmark_history(),
        security_master=master,
        benchmark_weights=_load_benchmark_weights(),
        mandate=_load_mandate(wallet_id),
    )
    result["wallet_id"] = wallet_id
    return result


def _list_tradeable_securities(wallet_id: str) -> dict[str, Any]:
    master = _load_security_master()
    current_by_isin: dict[str, dict[str, Any]] = {}
    as_of_date = None
    portfolio_snapshot = None
    portfolio_path = PORTFOLIO_ROOT / wallet_id / "portfolio_data.csv"
    if portfolio_path.is_file():
        snapshot, as_of = normalize_snapshot(pd.read_csv(portfolio_path), None)
        as_of_date = as_of.date().isoformat()
        portfolio_snapshot = summarize_current_snapshot(snapshot)
        current_by_isin = {
            str(row["ISIN_code"]): {
                "quantity": float(row["quantity/faceValue"]),
                "market_value": float(row["market_value"]),
                "weight_pct": float(row["percentage_to_net_asset"]) * 100,
                "security_name": str(row["name_of_the_instrument"]),
            }
            for row in snapshot.to_dict(orient="records")
        }
        master_isins = set(master["ISIN_code"])
        missing_current_securities = [
            {
                "ISIN_code": isin,
                "reuters_code": isin,
                "security_name": current["security_name"],
                "sector": "Unclassified",
                "issuer": isin,
            }
            for isin, current in current_by_isin.items()
            if isin not in master_isins
        ]
        if missing_current_securities:
            master = pd.concat(
                [master, pd.DataFrame(missing_current_securities)],
                ignore_index=True,
            )

    securities = []
    for row in master.to_dict(orient="records"):
        isin = str(row["ISIN_code"])
        current = current_by_isin.get(isin)
        securities.append(
            {
                "isin": isin,
                "reuters_code": str(row["reuters_code"]),
                "security_name": str(row["security_name"]),
                "sector": str(row["sector"]),
                "issuer": str(row["issuer"]),
                "currently_held": current is not None and current["quantity"] > 0,
                "current_quantity": current["quantity"] if current else 0.0,
                "current_market_value": current["market_value"] if current else 0.0,
                "current_weight_pct": current["weight_pct"] if current else 0.0,
            }
        )
    securities.sort(
        key=lambda item: (
            not item["currently_held"],
            item["security_name"].casefold(),
            item["isin"],
        )
    )
    return {
        "wallet_id": wallet_id,
        "as_of_date": as_of_date,
        "portfolio_snapshot": portfolio_snapshot,
        "securities": securities,
    }


@router.get("/wallets/{wallet_id}/pre-trade/securities")
async def list_pretrade_securities(wallet_id: str) -> dict[str, Any]:
    resolved_wallet = wallet_id.upper()
    if resolved_wallet not in WALLET_IDS:
        raise HTTPException(status_code=404, detail=f"Unknown wallet: {resolved_wallet}")
    try:
        return await asyncio.to_thread(_list_tradeable_securities, resolved_wallet)
    except PreTradeSimulationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        raise HTTPException(status_code=503, detail=f"Pre-trade data is unavailable: {exc}") from exc


@router.post("/wallets/{wallet_id}/pre-trade/simulations")
async def create_pretrade_simulation(wallet_id: str, request: PreTradeRequest) -> dict[str, Any]:
    resolved_wallet = wallet_id.upper()
    if resolved_wallet not in WALLET_IDS:
        raise HTTPException(status_code=404, detail=f"Unknown wallet: {resolved_wallet}")
    try:
        return await asyncio.to_thread(run_simulation, resolved_wallet, request)
    except PreTradeSimulationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        raise HTTPException(status_code=503, detail=f"Pre-trade data is unavailable: {exc}") from exc
