import json
import math
import base64
from datetime import datetime, timezone
from typing import Annotated, Optional, Dict, Any, List, Literal
from workflow.models import AgentState , ComplianceReport
from langchain_core.tools import tool
from langgraph.prebuilt import InjectedState
from memory.process_memory import MemoryVectorRetriever
from workflow.utils import analytics_value_type, tokenize_text


MemorySearchType = Literal["semantic", "bm25", "hybrid"]
MemoryReranker = Literal["none", "rrf", "cross_encoder"]
ChartMetricName = Literal[
    "monthly_return",
    "benchmark_egx_monthly_return",
    "portfolio_daily_net_profit",
    "portfolio_return",
    "portfolio_rolling_mean",
    "portfolio_rolling_std",
    "portfolio_rolling_sharpe",
    "portfolio_rolling_downside_std",
    "portfolio_rolling_sortino",
    "benchmark_egx_daily_DrawDown",
    "portfolio_daily_DrawDown",
    "benchmark_egx_return",
    "benchmark_egx_rolling_mean",
    "benchmark_egx_rolling_std",
    "benchmark_egx_rolling_sharpe",
    "benchmark_egx_rolling_downside_std",
    "benchmark_egx_rolling_sortino"
]
'''
1 - we need to standarize the data from the analytics to make all same keys like portfolio and benchmark have the same output structure,
look for daily returns, it is totally different !!
2- in returns daily in benchmark or any sequence should follow date and value not just a sequence of values
3- we need to handle nan values in any sequence like in sharpe ration because it will break the graph 
'''

def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _normalize_key(value: str) -> str:
    return value.lower().replace(" ", "_").replace("-", "_")


def _parse_date(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        if parsed.tzinfo is not None:
            parsed = parsed.astimezone(timezone.utc).replace(tzinfo=None)
        return parsed
    except (TypeError, ValueError):
        return None


def _clean_points(points: List[Any]) -> List[Dict[str, Any]]:
    cleaned = []
    for point in points:
        if not isinstance(point, (list, tuple)) or len(point) < 2:
            continue
        label, value = point[0], point[1]
        if label is not None and _is_number(value):
            cleaned.append({"date": str(label), "value": float(value)})
    return cleaned


def _find_metric_points(analytics: Dict[str, Any], metric_name: str) -> List[Dict[str, Any]]:
    metric_key = _normalize_key(metric_name)

    if metric_key in {"monthly_return", "benchmark_egx_monthly_return"}:
        prefix = "benchmark_egx_" if metric_key.startswith("benchmark") else ""
        points = []
        for year in analytics.get(f"{prefix}available_years", []):
            points.extend(analytics.get(f"{prefix}{year}_monthly_return", []))
        return _clean_points(points)


    normalized_analytics = {
        _normalize_key(str(key)): value for key, value in analytics.items()
    }
    direct_series = normalized_analytics.get(metric_key)
    if isinstance(direct_series, list):
        return _clean_points(direct_series)

    table_key = (
        "benchmark_egx_time_series_analysis"
        if metric_key.startswith("benchmark_egx_")
        else "portfolio_time_series_analysis"
    )
    points = [
        [row.get("date"), row.get(metric_key)]
        for row in analytics.get(table_key, [])
        if isinstance(row, dict)
    ]
    return _clean_points(points)


def _filter_points(
    points: List[Dict[str, Any]],
    start_date: str | None,
    end_date: str | None,
    periods: int | None,
) -> tuple[List[Dict[str, Any]], str]:
    start = _parse_date(start_date)
    end = _parse_date(end_date)

    if start or end:
        date_filtered = []
        for point in points:
            point_date = _parse_date(point["date"])
            if point_date is None:
                continue
            if start and point_date < start:
                continue
            if end and point_date > end:
                continue
            date_filtered.append(point)
        return date_filtered, "date_range"

    if periods is not None:
        return points[-max(1, int(periods)):], "last_n_periods"

    return points, "all_available"


def _plotly_line_image(
    title: str,
    series: List[Dict[str, Any]],
    yaxis_title: str = "Value",
) -> str:
    import plotly.graph_objects as go

    fig = go.Figure()
    for item in series:
        fig.add_trace(
            go.Scatter(
                x=[point["date"] for point in item["points"]],
                y=[point["value"] for point in item["points"]],
                mode="lines+markers",
                name=item["name"],
                line={"width": 3},
            )
        )

    fig.update_layout(
        title=title,
        template="plotly_white",
        width=900,
        height=460,
        margin={"l": 60, "r": 30, "t": 70, "b": 70},
        xaxis_title="Date",
        yaxis_title=yaxis_title,
    )
    image_bytes = fig.to_image(format="png")
    encoded = base64.b64encode(image_bytes).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _memory_user_id(state: AgentState) -> str:
    return state.get("user_id") or state.get("session_id") or "default_user"


def _search_memory(
    state: Annotated[AgentState, InjectedState],
    memory_type: Literal["semantic", "procedural", "episodic"],
    query: str,
    k: int = 5,
    search_type: MemorySearchType = "hybrid",
    reranker: MemoryReranker = "cross_encoder",
    metadata_filter: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    retriever = MemoryVectorRetriever(uid=_memory_user_id(state))
    return retriever.search(
        memory_type=memory_type,
        query=query,
        search_type=search_type,
        k=k,
        metadata_filter=metadata_filter,
        reranker=reranker,
    )


@tool
def create_metric_line_chart(
    metric_names: List[ChartMetricName],
    state: Annotated[AgentState, InjectedState],
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    periods: Optional[int] = 252,
) -> Dict[str, Any]:
    """
    Create a time-series line chart from stored portfolio analytics.

    Use this tool only when the user explicitly asks for a chart, graph, trend
    line, metric over time, or visual comparison. Do not use it merely to answer
    with an exact value or to add an unsolicited visualization. For a comparison,
    include multiple metrics only when the user asked to see them together and
    they share the same unit; otherwise request separate charts or explain that a
    shared y-axis is unsupported.

    Args:
        metric_names: Exact keys from the allowed ChartMetricName values. Pass
            one key for a single series. Pass two or more only for an explicitly
            requested, same-unit comparison. EGX keys are benchmark series.
        start_date: Inclusive ISO-8601 lower date/date-time bound when the user
            specifies a date range. May be used without end_date.
        end_date: Inclusive ISO-8601 upper date/date-time bound when the user
            specifies a date range. May be used without start_date.
        periods: Latest N observations when no date bound is supplied. Keep the
            default 252 unless the user requests another window; use None for all
            available observations. Date bounds take precedence over periods.

    Returns:
        Chart status, title, filter metadata, point count, explanation, and an
        image data URL when rendering succeeds. If status is unavailable, report
        the returned reason and do not claim a chart was created.
    """
    print("[TOOL] Graph node started...")
    print(f"Requested metrics: {metric_names}")
    analytics = state.get("portfolio_analytics", {})
    metric_names = list(dict.fromkeys(metric_names))
    if not metric_names:
        return {
            "type": "line_chart",
            "status": "unavailable",
            "title": "Metric Chart",
            "explanation": "At least one metric name is required.",
            "image_data_url": "",
        }

    start = _parse_date(start_date)
    end = _parse_date(end_date)
    if (start_date and start is None) or (end_date and end is None):
        return {
            "type": "line_chart",
            "status": "unavailable",
            "title": "Metric Chart",
            "explanation": "start_date and end_date must be valid ISO dates.",
            "image_data_url": "",
        }
    if start and end and start > end:
        return {
            "type": "line_chart",
            "status": "unavailable",
            "title": "Metric Chart",
            "explanation": "start_date must not be later than end_date.",
            "image_data_url": "",
        }

    percentage_metrics = {
        "monthly_return",
        "benchmark_egx_monthly_return",
        "portfolio_return",
        "portfolio_rolling_mean",
        "portfolio_rolling_std",
        "portfolio_rolling_downside_std",
        "portfolio_daily_DrawDown",
        "benchmark_egx_return",
        "benchmark_egx_rolling_mean",
        "benchmark_egx_rolling_std",
        "benchmark_egx_rolling_downside_std",
        "benchmark_egx_daily_DrawDown",
    }
    ratio_metrics = {
        "portfolio_rolling_sharpe",
        "portfolio_rolling_sortino",
        "benchmark_egx_rolling_sharpe",
        "benchmark_egx_rolling_sortino",
    }
    metric_units = {
        metric_name: (
            "Percentage"
            if metric_name in percentage_metrics
            else "Ratio"
            if metric_name in ratio_metrics
            else "Money"
        )
        for metric_name in metric_names
    }
    units = set(metric_units.values())
    if len(units) > 1:
        return {
            "type": "line_chart",
            "status": "unavailable",
            "title": "Metric Chart",
            "explanation": "Metrics with different units cannot share one y-axis.",
            "image_data_url": "",
            "metric_units": metric_units,
        }

    raw_series = [
        {
            "metric_name": metric_name,
            "name": metric_name.replace("_", " ").title().replace("Egx", "EGX"),
            "points": _find_metric_points(analytics, metric_name),
        }
        for metric_name in metric_names
    ]
    missing_metrics = [item["metric_name"] for item in raw_series if not item["points"]]
    if missing_metrics:
        return {
            "type": "line_chart",
            "status": "unavailable",
            "title": "Metric Chart",
            "explanation": f"No chartable numeric series was found for: {', '.join(missing_metrics)}.",
            "image_data_url": "",
            "missing_metrics": missing_metrics,
        }

    selected_series = []
    filter_used = "all_available"
    for item in raw_series:
        selected_points, current_filter = _filter_points(item["points"], start_date, end_date, periods)
        if not selected_points:
            return {
                "type": "line_chart",
                "status": "unavailable",
                "title": "Metric Chart",
                "explanation": f"No data was found in the requested date range for: {item['metric_name']}.",
                "image_data_url": "",
                "filter_used": current_filter,
            }
        selected_series.append({"name": item["name"], "points": selected_points})
        filter_used = current_filter

    title = " vs ".join(item["name"] for item in selected_series)
    points_count = sum(len(item["points"]) for item in selected_series)
    try:
        image_data_url = _plotly_line_image(title, selected_series, next(iter(units)))
        status = "created"
        explanation = (
            f"Generated a Plotly line chart for {len(selected_series)} metric(s) using "
            f"{points_count} total point(s). Filter used: {filter_used}."
        )
    except Exception as exc:
        image_data_url = ""
        status = "unavailable"
        explanation = (
            "The metric data was found, but Plotly image rendering failed. "
            "Make sure plotly and kaleido are installed. "
            f"Original error: {exc}"
        )

    return {
        "type": "line_chart",
        "status": status,
        "title": title,
        "explanation": explanation,
        "image_data_url": image_data_url,
        "filter_used": filter_used,
        "points_count": points_count,
    }

@tool
def call_compliance_report(state: Annotated[AgentState, InjectedState])-> ComplianceReport:
    """
    Retrieve the portfolio's existing Investment Policy Statement (IPS) audit.

    Always use this tool for questions about compliance status, policy adherence,
    violations or breaches, exclusions, concentration/single-stock/sector limits,
    minimum Sharpe or cash requirements, borderline risk-limit warnings, or
    whether a holding or portfolio follows the IPS. Also use it before giving
    compliance-related recommendations.

    Do not reconstruct compliance from analytics, schema descriptions, or memory.
    The tool takes no model-supplied arguments because portfolio state is injected.
    Base the answer only on populated report fields; distinguish BREACH from
    WARNING and disclose when the report lacks the requested check.
    """
    print("[TOOL] Getting Compliance node started...")
    return state.get('compliance_report' , {})

@tool
def call_portfolio_raw_data(state : Annotated[AgentState, InjectedState])->Dict[str, Any]:
    """
    Retrieve stored raw portfolio holdings rather than computed analytics.

    Use for exact holding-level facts such as security names, tickers, quantities,
    recorded weights, sectors, cash positions, or the raw positions needed for a
    user-requested holdings list. Do not use for calculated performance/risk
    metrics, time-series columns, charts, IPS compliance, or recalled user facts.
    Portfolio state is injected; never ask the user to supply it as an argument.
    """
    print("[TOOL] Getting Portfolio Raw Data node started...")
    return state.get('portfolio_holdings' , {})


# @tool
# def get_analytics_keys(
#     query: str,
#     state: Annotated[AgentState, InjectedState],
#     limit: int = 10,
# ) -> Dict[str, Any]:
#     """
#     Search analytics metadata to discover exact key names matching the user's
#     wording. This returns schema entries only, never authoritative metric values.
#     """
#     print("[TOOL] Analytics schema key search started...")
#     schema_entries = state.get("analytics_schema", {}).get("entries") or []
#     query_tokens = tokenize_text(query)
#     matches = []

#     for entry in schema_entries:
#         searchable = " ".join(
#             [
#                 str(entry.get("key", "")),
#                 str(entry.get("description", "")),
#                 " ".join(entry.get("columns", [])),
#             ]
#         )
#         entry_tokens = tokenize_text(searchable)
#         score = len(query_tokens & entry_tokens)

#         if query.lower() in searchable.lower():
#             score += 5

#         if score <= 0:
#             continue

#         matches.append(
#             {
#                 "key": entry["key"],
#                 "type": entry["type"],
#                 "description": entry["description"],
#                 "columns": entry.get("columns", []),
#                 "score": score,
#             }
#         )

#     matches.sort(key=lambda item: item["score"], reverse=True)
#     return {"query": query, "matches": matches[: max(1, limit)]}


@tool
def get_analytics_values(
    keys: list[str],
    state: Annotated[AgentState, InjectedState],
) -> Dict[str, Any]:
    """
    Retrieve current values for exact top-level analytics keys.

    Use when the selected analytics schema identifies the requested metric as a
    direct top-level key, for example `total_return`, `Daily_return_egx`, or
    `current_portfolio_value`. Batch all known required keys into one call,
    including both portfolio and EGX keys for a requested numeric comparison.

    Args:
        keys: Unique, exact, case-sensitive key names copied from the selected
            schema. Do not pass natural-language metric labels or guess key names.

    Do not use for a metric stored as a column inside a table; use
    `get_analytics_table_columns` instead. Do not use for compliance decisions,
    memory, or an explicitly requested chart. A `not_found` result means the key
    was unavailable; do not estimate or calculate a replacement value.
    """
    analytics_retrieved = {}
    print("[TOOL] Analytics exact value lookup started...")
    analytics = state.get("portfolio_analytics", {})
    for key in keys:
        if key not in analytics:
            analytics_retrieved[key] = {
                "status": "not_found",
                "key": key,
                "message": "Analytics key was not found.",
            }
        else:
            analytics_retrieved[key] = {
                "status": "found",
                "key": key,
                "value": analytics[key],
            }

    return analytics_retrieved
    


@tool
def get_analytics_table_columns(
    table_key: str,
    columns: list[str],
    state: Annotated[AgentState, InjectedState],
) -> Dict[str, Any]:
    """
    Retrieve observations for exact columns in a table-like analytics section.

    Use when the selected schema places the requested metric inside a list of row
    objects, commonly portfolio or EGX time-series analysis. This is the correct
    tool for historical observations and rolling metrics stored by row. The tool
    automatically includes each row's `date` when present.

    Args:
        table_key: Exact, case-sensitive top-level table key from the selected
            analytics schema; do not pass a natural-language table name.
        columns: Unique, exact, case-sensitive column names from that table,
            such as rolling_sharpe or rolling_sortino. Request all columns needed
            for the answer in one call; `date` need not be requested.

    Do not use for direct top-level values (`get_analytics_values`), compliance,
    memory, or rendering an explicitly requested chart
    (`create_metric_line_chart`). If a table or column is not found, do not infer
    its values from similarly named fields.
    """
    print("[TOOL] Analytics table column lookup started...")
    analytics = state.get("portfolio_analytics", {})
    table = analytics.get(table_key)
    analytics_retrieved = {}
    if not isinstance(table, list):
        return {
            "status": "not_found",
            "table_key": table_key,
            "columns": columns,
            "message": "Table key was not found or is not a list.",
        }

    rows = [row for row in table if isinstance(row, dict)]
    available_columns = set()
    available_columns.update(rows[0].keys())
    founded_columns = set(columns) & available_columns
    not_found_columns = set(columns) - available_columns
    
    if not_found_columns:
        analytics_retrieved['not_found_columns'] = {
            "table_key": table_key,
            "not_found_columns": list(not_found_columns),
            "message": "these requested columns were not found in the table.",
        }
    founded_columns = list(founded_columns)
    data = []
    for row in rows:
        selected = {column: row[column] for column in founded_columns if column in row}
        if "date" in row:
            selected["date"] = row["date"]
        data.append(selected)

    analytics_retrieved['founded_columns'] = {
        "table_key": table_key,
        "founded_columns": founded_columns,
        "data": data,
        "message": "these requested columns were found and returned with their data."
        }
    return analytics_retrieved


@tool
def search_semantic_memory(
    query: str,
    state: Annotated[AgentState, InjectedState],
    k: int = 5,
    search_type: MemorySearchType = "hybrid",
    metadata_filter: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """
    Recall durable facts learned in earlier conversations.

    WHEN TO USE: the current answer depends on a stable fact not present in the
    visible conversation, or the user asks what is remembered about them, an
    entity, project, company, tool, ticker, or enduring investment preference.
    Semantic memory answers "what is or remains true?"

    DO NOT USE for response-format/tone/workflow instructions (use procedural
    memory), prior task outcomes or lessons (use episodic memory), generic
    knowledge, current portfolio analytics, or IPS compliance. Memory is
    non-authoritative prior context: ignore irrelevant results and prefer the
    user's latest statement when it conflicts.

    Args:
        query: Self-contained retrieval question naming the entity and desired
            fact, with exact names/tickers when known. Ask for one coherent fact
            set rather than copying the entire user message.
        k: Maximum results. Use a small set (normally 3-5) and only consume
            records that directly answer the retrieval question.
        search_type: Use `hybrid` by default; `bm25` when exact identifiers or
            wording dominate; `semantic` when paraphrased meaning dominates.
        metadata_filter: Optional exact-match metadata filter only when the field
            and value are known, such as `{"entity": "User"}` or
            `{"attribute": "risk_preference"}`. Omit speculative filters.

    Returns:
        Ranked records containing content, metadata, relevance score, and search
        type. An empty list means no supported memory was found.
    """
    print("[TOOL] Semantic Memory node started...")
    return _search_memory(state, "semantic", query, k, search_type, "cross_encoder", metadata_filter)


@tool
def search_procedural_memory(
    query: str,
    state: Annotated[AgentState, InjectedState],
    k: int = 5,
    search_type: MemorySearchType = "hybrid",
    metadata_filter: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """
    Recall reusable user-specific rules for how the assistant should behave.

    WHEN TO USE: the user refers to a preferred or previous way of working ("as
    usual", "same format", "remember my preference"), or the current task may be
    governed by a saved correction about tone, language, formatting, answer
    length, constraints, or a repeated workflow. Procedural memory answers "how
    should this kind of request be handled?"

    DO NOT USE for stable entity/project/investment facts (use semantic memory),
    prior session results or troubleshooting lessons (use episodic memory),
    current analytics, or compliance evidence. Apply only a rule whose trigger
    matches the present request. Current system instructions and the user's latest
    explicit direction override any retrieved rule.

    Args:
        query: Self-contained description of the current task and the behavior,
            formatting, language, or workflow constraint that may apply.
        k: Maximum results. Use a small set (normally 3-5) and apply only directly
            relevant, non-conflicting rules.
        search_type: Use `hybrid` by default; `bm25` for exact named formats or
            wording; `semantic` for conceptually similar situations.
        metadata_filter: Optional exact-match metadata filter only when known,
            such as `{"importance": 10}` or an exact `trigger_condition`. Omit
            speculative filters.

    Returns:
        Ranked rule records containing content, metadata, relevance score, and
        search type. An empty list means no applicable saved rule was found.
    """
    print("[TOOL] Procedural Memory node started...")
    return _search_memory(state, "procedural", query, k, search_type, "cross_encoder", metadata_filter)


@tool
def search_episodic_memory(
    query: str,
    state: Annotated[AgentState, InjectedState],
    k: int = 5,
    search_type: MemorySearchType = "hybrid",
    metadata_filter: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """
    Recall relevant prior conversation episodes and their outcomes or lessons.

    WHEN TO USE: the user asks what happened in an earlier session, refers to a
    previous task/decision/problem, or the current situation resembles a prior
    episode whose outcome, blocker, successful approach, or pitfall could improve
    the response. Episodic memory answers "what happened before, and what did we
    learn from it?"

    DO NOT USE for durable facts (use semantic memory), standing response rules
    (use procedural memory), generic knowledge, current analytics, or IPS
    compliance. Treat retrieved episodes as experience, not proof that the same
    facts or outcome apply now; verify current conditions with current tools.

    Args:
        query: Self-contained description of the earlier or analogous task,
            problem, desired outcome, and exact project/entity names when known.
        k: Maximum results. Use a small set (normally 3-5) and rely only on
            episodes that closely match the present situation.
        search_type: Use `hybrid` by default; `bm25` for exact names or past-task
            wording; `semantic` for analogous problems expressed differently.
        metadata_filter: Optional exact-match metadata filter only when known,
            such as `{"goal": "..."}` or `{"has_issues": true}`. Omit speculative
            filters.

    Returns:
        Ranked episode records containing content, metadata, relevance score, and
        search type. An empty list means no relevant prior episode was found.
    """
    print("[TOOL] Episodic Memory node started...")
    return _search_memory(state, "episodic", query, k, search_type, "cross_encoder", metadata_filter)



supervisor_tools = [
    call_compliance_report,
    # call_portfolio_raw_data,
    # get_analytics_keys,
    get_analytics_values,
    get_analytics_table_columns,
    create_metric_line_chart,
    search_semantic_memory,
    search_procedural_memory,
    search_episodic_memory,
]
