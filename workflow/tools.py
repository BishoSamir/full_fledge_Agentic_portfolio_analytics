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
    Create a Plotly line chart for one or more compatible portfolio metrics.

    Args:
        metric_names: One or more known chartable metric keys. Use multiple
            metric names when the user wants a comparison in the same graph.
            Allowed values are defined by ChartMetricName and include portfolio
            and benchmark returns, rolling statistics, drawdowns, monthly
            returns, and portfolio daily net profit. Metrics with incompatible
            units cannot be combined in one chart.
        start_date: Optional ISO date/date-time lower bound.
        end_date: Optional ISO date/date-time upper bound.
        periods: Optional number of latest points to use when no date bounds
            are provided. Use None to include all available points.

    Returns:
        A dictionary with chart title, explanation, and image_data_url.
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
    Use when the user asks about IPS compliance, policy breaches, violations,
    risk limits, concentration limits, or whether the portfolio follows policy.
    Returns the stored compliance report.
    """
    print("[TOOL] Getting Compliance node started...")
    return state.get('compliance_report' , {})

@tool
def call_portfolio_raw_data(state : Annotated[AgentState, InjectedState])->Dict[str, Any]:
    """
    Use when the user asks about raw portfolio data: holdings, securities,
    tickers, quantities, weights, sectors, cash, or top positions.
    Returns the stored portfolio holdings data.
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
#     Search the analytics schema only. Use this when you need to discover the
#     exact analytics key for a user's wording. Does not return metric values.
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
    Retrieve exact values for one or more top-level analytics keys.

    Use this after the model has identified exact keys from the analytics
    schema, such as total_return, Daily_return_egx, or current_portfolio_value.
    This tool is for direct analytics keys only; use
    get_analytics_table_columns for metrics stored inside table-like sections.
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
    Retrieve exact columns from a table-like analytics section.

    Use this when the metric is stored inside rows of a list-of-dictionaries
    table, such as time_series_analysis. Pass the table key and the exact
    column names needed, for example rolling_sharpe or rolling_sortino.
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
    Search semantic memory for durable facts, entities, preferences, project facts,
    and other stable knowledge from previous conversations.

    Args:
        query: Natural language retrieval query.
        k: Maximum number of memories to return.
        search_type: semantic, bm25, or hybrid retrieval.
        reranker: none, rrf, or cross_encoder reranking.
        metadata_filter: Optional exact Chroma metadata filter.

    Returns:
        List of matching semantic memory records.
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
    Search procedural memory for reusable instructions about how the assistant
    should behave, format responses, or handle repeated workflows.

    Args:
        query: Natural language retrieval query.
        k: Maximum number of memories to return.
        search_type: semantic, bm25, or hybrid retrieval.
        metadata_filter: Optional exact Chroma metadata filter.

    Returns:
        List of matching procedural memory records.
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
    Search episodic memory for previous conversation episodes, outcomes,
    lessons learned, and similar prior situations.

    Args:
        query: Natural language retrieval query.
        k: Maximum number of memories to return.
        search_type: semantic, bm25, or hybrid retrieval.
        reranker: none, rrf, or cross_encoder reranking.
        metadata_filter: Optional exact Chroma metadata filter.

    Returns:
        List of matching episodic memory records.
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
