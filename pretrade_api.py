"""FastAPI endpoints and file loaders for the pre-trade simulator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import APIRouter, HTTPException

from pretrade_simulator import (
    PreTradeRequest,
    PreTradeSimulationError,
    normalize_snapshot,
    simulate_pretrade,
    summarize_current_snapshot,
)


BASE_DIR = Path(__file__).resolve().parent
ANALYTICS_DIR = BASE_DIR / "advanced_analytics"
HISTORICAL_DATA_DIR = ANALYTICS_DIR / "EGX_Historical_Data"
SECURITY_MASTER_PATH = HISTORICAL_DATA_DIR / "egx100_security_master.json"
BENCHMARK_WEIGHTS_PATH = ANALYTICS_DIR / "EGX_Index" / "EGX30.csv"
WALLET_IDS = ("MASR41", "MASR54", "MASR73", "MISR50")

router = APIRouter(tags=["pre-trade"])


def _text(value: Any) -> str:
    """Return a trimmed string, treating pandas missing values as empty text."""
    if pd.isna(value):
        return ""
    return str(value).strip()


def _portfolio_path(wallet_id: str) -> Path:
    """Build the expected portfolio CSV path for a wallet identifier."""
    return ANALYTICS_DIR / wallet_id / "portfolio_data.csv"


def _read_portfolio(wallet_id: str) -> pd.DataFrame:
    """Load one wallet's portfolio CSV or fail with a simulation-friendly error."""
    path = _portfolio_path(wallet_id)
    if not path.is_file():
        raise PreTradeSimulationError(f"Portfolio input is unavailable for {wallet_id}.")
    return pd.read_csv(path)


def _read_egx30_reference() -> pd.DataFrame:
    """Load the EGX30 ISIN, ticker, name, and optional weight reference table."""
    if not BENCHMARK_WEIGHTS_PATH.is_file():
        raise PreTradeSimulationError("The EGX30 security reference is unavailable.")

    reference = pd.read_csv(BENCHMARK_WEIGHTS_PATH)
    if len(reference.columns) < 3:
        raise PreTradeSimulationError("The EGX30 security reference has an unexpected schema.")
    return reference


def _historical_files() -> list[Path]:
    """Return the historical CSV files that define which securities are tradeable."""
    if not HISTORICAL_DATA_DIR.is_dir():
        raise PreTradeSimulationError("The EGX historical data directory is unavailable.")

    files = sorted(HISTORICAL_DATA_DIR.glob("*.csv"))
    if not files:
        raise PreTradeSimulationError("The EGX historical data directory contains no CSV files.")
    return files


def _read_security_master() -> pd.DataFrame:
    """Load and validate the versioned EGX100 security source of truth."""
    if not SECURITY_MASTER_PATH.is_file():
        raise PreTradeSimulationError("The EGX100 security master is unavailable.")

    try:
        with SECURITY_MASTER_PATH.open(encoding="utf-8") as source:
            payload = json.load(source)
    except (OSError, json.JSONDecodeError) as exc:
        raise PreTradeSimulationError("The EGX100 security master is invalid.") from exc

    securities = payload.get("securities") if isinstance(payload, dict) else None
    if not isinstance(securities, list) or not securities:
        raise PreTradeSimulationError("The EGX100 security master contains no securities.")

    master = pd.DataFrame(securities)
    required = {"isin", "reuters_code", "security_name", "sector"}
    missing = sorted(required - set(master.columns))
    if missing:
        raise PreTradeSimulationError(
            f"The EGX100 security master is missing fields: {', '.join(missing)}."
        )

    for column in required:
        master[column] = master[column].map(_text)
    master["isin"] = master["isin"].str.upper()
    master["reuters_code"] = master["reuters_code"].str.upper()
    if (master["isin"] == "").any() or (master["reuters_code"] == "").any():
        raise PreTradeSimulationError("The EGX100 security master contains blank ISIN or Reuters codes.")
    if master["isin"].duplicated().any() or master["reuters_code"].duplicated().any():
        raise PreTradeSimulationError("The EGX100 security master contains duplicate ISIN or Reuters codes.")
    return master


def _load_security_master() -> pd.DataFrame:
    """Return the official EGX100 master and flag securities with local prices.

    The JSON supplies every identifier and label. Historical price files only
    decide whether a constituent can be traded in the local simulator.
    """
    source = _read_security_master()
    historical_tickers = {path.stem.strip().upper() for path in _historical_files()}
    master = source.rename(columns={"isin": "ISIN_code"}).copy()
    master["code"] = master["reuters_code"].str.removesuffix(".CA")
    master["issuer"] = master["security_name"]
    master["has_historical_price"] = master["reuters_code"].isin(historical_tickers)
    return master[
        [
            "ISIN_code",
            "code",
            "reuters_code",
            "security_name",
            "sector",
            "issuer",
            "has_historical_price",
        ]
    ]


def _load_benchmark_weights() -> dict[str, float]:
    """Map EGX30 ISINs to validated decimal benchmark weights."""
    reference = _read_egx30_reference()
    if len(reference.columns) < 4:
        raise PreTradeSimulationError("The EGX30 security reference does not contain weights.")

    isin_column = reference.columns[0]
    weight_column = reference.columns[3]
    weights = {}
    for row in reference.to_dict(orient="records"):
        isin = _text(row[isin_column]).upper()
        weight = pd.to_numeric(row[weight_column], errors="coerce")
        if not isin or pd.isna(weight) or not 0 <= float(weight) <= 100:
            raise PreTradeSimulationError("The EGX30 security reference contains an invalid weight.")
        if isin in weights:
            raise PreTradeSimulationError("The EGX30 security reference contains a duplicate ISIN.")
        weights[isin] = float(weight) / 100

    total_weight = sum(weights.values())
    if not weights or not 0.99 <= total_weight <= 1.01:
        raise PreTradeSimulationError(
            f"The EGX30 benchmark weights sum to {total_weight:.2%}, not approximately 100%."
        )
    return {isin: weight / total_weight for isin, weight in weights.items()}


def _read_price_history(path: Path) -> pd.DataFrame | None:
    """Read one historical CSV and return its raw table."""
    try:
        return pd.read_csv(path)
    except (OSError, pd.errors.ParserError):
        return None


def _load_security_prices(master: pd.DataFrame) -> pd.DataFrame:
    """Create a dated close-price table for the tradeable securities."""
    ticker_to_isin = dict(zip(master["reuters_code"].str.upper(), master["ISIN_code"].str.upper()))
    histories: dict[str, pd.Series] = {}

    for path in _historical_files():
        isin = ticker_to_isin.get(path.stem.upper())
        if not isin:
            continue
        source = _read_price_history(path)
        if source is None:
            continue

        columns = {str(column).strip().lower(): column for column in source.columns}
        if "date" not in columns or "close" not in columns:
            continue

        dates = pd.to_datetime(source[columns["date"]], errors="coerce")
        close_text = source[columns["close"]].astype(str).str.replace(",", "", regex=False)
        closes = pd.to_numeric(close_text, errors="coerce")
        valid = dates.notna() & closes.notna() & (closes > 0)
        history = pd.Series(
            closes.loc[valid].to_numpy(),
            index=dates.loc[valid],
            name=isin,
        ).sort_index()
        history = history[~history.index.duplicated(keep="last")]
        if not history.empty:
            histories[isin] = history

    if not histories:
        raise PreTradeSimulationError("No security price history is available.")

    prices = pd.concat(histories.values(), axis=1).sort_index()
    return prices.loc[:, ~prices.columns.duplicated()]


def run_simulation(wallet_id: str, request: PreTradeRequest) -> dict[str, Any]:
    """Load every input for a wallet, run the simulator, and attach the wallet ID."""
    portfolio = _read_portfolio(wallet_id)
    master = _load_security_master()
    result = simulate_pretrade(
        request=request,
        portfolio=portfolio,
        market_prices=_load_security_prices(master),
        security_master=master,
        benchmark_weights=_load_benchmark_weights(),
    )
    result["wallet_id"] = wallet_id
    return result


def _current_portfolio(wallet_id: str) -> tuple[dict[str, dict[str, Any]], str | None, dict[str, Any] | None]:
    """Return current holdings, snapshot date, and totals for the picker endpoint.

    A missing portfolio produces empty values because the picker can still show
    the market universe; malformed existing data is allowed to fail normally.
    """
    path = _portfolio_path(wallet_id)
    if not path.is_file():
        return {}, None, None

    snapshot, as_of = normalize_snapshot(pd.read_csv(path), None)
    holdings = {}
    for row in snapshot.to_dict(orient="records"):
        holdings[row["ISIN_code"]] = {
            "quantity": float(row["quantity/faceValue"]),
            "market_value": float(row["market_value"]),
            "weight_pct": float(row["percentage_to_net_asset"]) * 100,
        }
    return holdings, as_of.date().isoformat(), summarize_current_snapshot(snapshot)


def _list_tradeable_securities(wallet_id: str) -> dict[str, Any]:
    """Build the security-picker payload and annotate securities already held."""
    holdings, as_of_date, portfolio_snapshot = _current_portfolio(wallet_id)
    securities = []

    master = _load_security_master()
    tradeable = master.loc[master["has_historical_price"]]
    for row in tradeable.to_dict(orient="records"):
        current = holdings.get(row["ISIN_code"], {})
        securities.append(
            {
                "isin": row["ISIN_code"],
                "code": row["code"],
                "reuters_code": row["reuters_code"],
                "security_name": row["security_name"],
                "sector": row["sector"],
                "issuer": row["issuer"],
                "currently_held": current.get("quantity", 0) > 0,
                "current_quantity": current.get("quantity", 0.0),
                "current_market_value": current.get("market_value", 0.0),
                "current_weight_pct": current.get("weight_pct", 0.0),
            }
        )

    securities.sort(key=lambda security: (not security["currently_held"], security["code"]))
    return {
        "wallet_id": wallet_id,
        "as_of_date": as_of_date,
        "portfolio_snapshot": portfolio_snapshot,
        "securities": securities,
    }


def _validate_wallet(wallet_id: str) -> str:
    """Normalize a wallet ID to uppercase or raise an HTTP 404 for unknown IDs."""
    wallet_id = wallet_id.upper()
    if wallet_id not in WALLET_IDS:
        raise HTTPException(status_code=404, detail=f"Unknown wallet: {wallet_id}")
    return wallet_id


@router.get("/wallets/{wallet_id}/pre-trade/securities")
def list_pretrade_securities(wallet_id: str) -> dict[str, Any]:
    """Serve the tradeable-security picker and map local-data failures to HTTP errors."""
    wallet_id = _validate_wallet(wallet_id)
    try:
        return _list_tradeable_securities(wallet_id)
    except PreTradeSimulationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        raise HTTPException(status_code=503, detail=f"Pre-trade data is unavailable: {exc}") from exc


@router.post("/wallets/{wallet_id}/pre-trade/simulations")
def create_pretrade_simulation(wallet_id: str, request: PreTradeRequest) -> dict[str, Any]:
    """Simulate a validated trade basket without placing or persisting any order."""
    wallet_id = _validate_wallet(wallet_id)
    try:
        return run_simulation(wallet_id, request)
    except PreTradeSimulationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        raise HTTPException(status_code=503, detail=f"Pre-trade data is unavailable: {exc}") from exc
