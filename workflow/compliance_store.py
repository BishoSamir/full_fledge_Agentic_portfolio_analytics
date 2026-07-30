import hashlib
import json
import math
import os
import tempfile
import threading
from datetime import date, datetime, time, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

from workflow.models import ComplianceReport


BASE_DIR = Path(__file__).resolve().parent.parent
COMPLIANCE_REVIEW_STORE_PATH = BASE_DIR / "data" / "compliance_reviews.json"
_STORE_LOCK = threading.RLock()


def _json_compatible(value: Any) -> Any:
    """Convert state values into deterministic, standards-compliant JSON data."""
    if isinstance(value, BaseModel):
        return _json_compatible(value.model_dump(mode="json"))
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (datetime, date, time)):
        return value.isoformat()
    if isinstance(value, dict):
        return {
            str(key): _json_compatible(item)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple, set)):
        return [_json_compatible(item) for item in value]
    if value is None or isinstance(value, (str, int, bool)):
        return value
    return str(value)


def _fingerprint(value: Any) -> str:
    payload = json.dumps(
        _json_compatible(value),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _empty_store() -> dict[str, Any]:
    return {"version": 1, "shared_policy": {}, "wallet_reports": {}}


def _read_store_unlocked(path: Path) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as file:
            stored = json.load(file)
    except FileNotFoundError:
        return _empty_store()
    except json.JSONDecodeError:
        return _empty_store()

    if not isinstance(stored, dict):
        return _empty_store()
    shared_policy = stored.get("shared_policy")
    wallet_reports = stored.get("wallet_reports")
    return {
        "version": 1,
        "shared_policy": shared_policy if isinstance(shared_policy, dict) else {},
        "wallet_reports": wallet_reports if isinstance(wallet_reports, dict) else {},
    }


def _write_store_unlocked(path: Path, stored: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.stem}-",
        suffix=".tmp",
        dir=path.parent,
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as file:
            json.dump(
                stored,
                file,
                ensure_ascii=False,
                indent=2,
                allow_nan=False,
            )
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def load_compliance_review(
    wallet_id: str,
    portfolio_analytics: dict[str, Any],
    *,
    path: Path | None = None,
) -> dict[str, Any]:
    """Load the shared IPS and the valid compliance report for one wallet.

    The source IPS and extracted policies are global because every wallet follows
    the same mandate. A report is returned only for the requested wallet and only
    when its saved analytics and policy fingerprints still match.
    """
    resolved_path = path or COMPLIANCE_REVIEW_STORE_PATH
    resolved_wallet_id = str(wallet_id).strip().upper()
    result: dict[str, Any] = {
        "IPS_source_text": "",
        "IPS": {},
        "compliance_report": {},
        "compliance_review_ready": False,
    }
    if not resolved_wallet_id:
        return result

    with _STORE_LOCK:
        stored = _read_store_unlocked(resolved_path)

    shared_policy = stored["shared_policy"]
    source_policy = shared_policy.get("source_policy")
    extracted_policies = shared_policy.get("extracted_policies")
    policy_fingerprint = shared_policy.get("fingerprint")
    if (
        not isinstance(source_policy, str)
        or not source_policy.strip()
        or not isinstance(extracted_policies, dict)
        or not isinstance(policy_fingerprint, str)
    ):
        return result

    result["IPS_source_text"] = source_policy
    result["IPS"] = extracted_policies

    saved_report = stored["wallet_reports"].get(resolved_wallet_id)
    if not isinstance(saved_report, dict):
        return result
    if saved_report.get("policy_fingerprint") != policy_fingerprint:
        return result
    if saved_report.get("analytics_fingerprint") != _fingerprint(portfolio_analytics):
        return result

    try:
        report = ComplianceReport.model_validate(saved_report.get("compliance_report"))
    except ValidationError:
        return result

    result["compliance_report"] = report
    result["compliance_review_ready"] = True
    return result


def save_compliance_review(
    wallet_id: str,
    source_policy: str,
    extracted_policies: Any,
    compliance_report: Any,
    portfolio_analytics: dict[str, Any],
    *,
    path: Path | None = None,
) -> None:
    """Persist one completed review with shared-policy and wallet-specific scope."""
    resolved_path = path or COMPLIANCE_REVIEW_STORE_PATH
    resolved_wallet_id = str(wallet_id).strip().upper()
    normalized_source = str(source_policy or "")
    normalized_policies = _json_compatible(extracted_policies)
    normalized_report = _json_compatible(compliance_report)

    if not resolved_wallet_id:
        raise ValueError("wallet_id is required to save a compliance review.")
    if not normalized_source.strip():
        raise ValueError("source_policy is required to save a compliance review.")
    if not isinstance(normalized_policies, dict):
        raise TypeError("extracted_policies must be a mapping or Pydantic model.")
    validated_report = ComplianceReport.model_validate(normalized_report)
    normalized_report = validated_report.model_dump(mode="json")

    policy_payload = {
        "source_policy": normalized_source,
        "extracted_policies": normalized_policies,
    }
    policy_fingerprint = _fingerprint(policy_payload)
    saved_at = datetime.now(timezone.utc).isoformat()

    with _STORE_LOCK:
        stored = _read_store_unlocked(resolved_path)
        previous_policy_fingerprint = stored["shared_policy"].get("fingerprint")
        if previous_policy_fingerprint != policy_fingerprint:
            stored["wallet_reports"] = {}

        stored["shared_policy"] = {
            **policy_payload,
            "fingerprint": policy_fingerprint,
            "saved_at": saved_at,
        }
        stored["wallet_reports"][resolved_wallet_id] = {
            "compliance_report": normalized_report,
            "policy_fingerprint": policy_fingerprint,
            "analytics_fingerprint": _fingerprint(portfolio_analytics),
            "saved_at": saved_at,
        }
        _write_store_unlocked(resolved_path, stored)
