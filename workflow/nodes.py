import json
from typing import Dict, Any
from langchain_core.messages import BaseMessage, SystemMessage, HumanMessage, AIMessage, ToolMessage, RemoveMessage
from langgraph.graph.message import REMOVE_ALL_MESSAGES

from workflow.models import AgentState, AnalyticsSectionRoute, ComplianceReport , EvaluatorFeedback
from workflow.utils import retrieve_pdf_policy
from workflow.prompts import SUPERVISOR_SYSTEM_PROMPT, RISK_MANAGER_SYSTEM_PROMPT , POLICY_EXTRACTOR_AUDITOR_EVAL_PROMPT 
from workflow.brain import AIBrain
from workflow.tools import supervisor_tools


supervisor_llm = AIBrain(tools = supervisor_tools)
analytics_router_llm = AIBrain()
risk_manager_llm = AIBrain()
policy_extractor_auditor_llm = AIBrain()
'''
Note from 30/7/2026 : we still need to make the IPS work and populate it is specific folder and any other request when initiated could read from the folder and use it directly without doing the same workflow again. 
'''
def _extract_ai_message(message):
    core_msg = {
        "content": message.content or "",
        "reasoning": message.additional_kwargs.get("reasoning_content"),
        "tool_calls": [
            {
                "id": call["id"],
                "name": call["name"],
                "args": call["args"],
            }
            for call in message.tool_calls
        ],
    }
    return AIMessage(**core_msg)
    
    
def _normalize_provider_messages(messages: list[BaseMessage]) -> list[BaseMessage]:
    normalized = []
    for message in messages:
        if isinstance(message, AIMessage):
            additional_kwargs = dict(message.additional_kwargs)
            additional_kwargs.pop("images", None)
            normalized.append(
                message.model_copy(update={"additional_kwargs": additional_kwargs})
            )
            continue


        if not isinstance(message, ToolMessage):
            normalized.append(message)
            continue

        try:
            payload = json.loads(message.content)
        except json.JSONDecodeError:
            normalized.append(message)
            continue

        if not isinstance(payload, dict) or payload.get("type") != "line_chart":
            normalized.append(message)
            continue

        payload["image_available"] = bool(payload.get("image_data_url"))
        payload.pop("image_data_url", None)
        normalized.append(message.model_copy(update={"content": json.dumps(payload, default=str)}))

    return normalized


def _compact_history(
    messages: list[BaseMessage], system_prompt: SystemMessage
) -> list[BaseMessage] | None:
    """Persist a 10k-token conversation memory when a new request exceeds 100k."""
    if not messages or not isinstance(messages[-1], HumanMessage):
        return None  # Never compact midway through a tool-call loop.

    # Approximation: one token is roughly three quarters of an English word.
    token_count = lambda values: sum(
        len(str(message.content).split()) * 4 / 3 for message in values
    )
    if token_count([system_prompt, *messages]) <= 100_000:
        return None

    latest_question = messages[-1]
    transcript = "\n\n".join(
        f"{'User' if isinstance(message, HumanMessage) else 'Assistant'}: {message.content}"
        for message in messages[:-1]
        if isinstance(message, (HumanMessage, AIMessage))
    )
    try:
        summary = AIBrain().chat.invoke(
            [
                SystemMessage(
                    content=(
                        "Summarize this conversation for future turns. Preserve facts, "
                        "constraints, preferences, and unresolved items; omit tool mechanics."
                    )
                ),
                HumanMessage(content=transcript),
            ]
        ).content
    except Exception:
        summary = transcript


    return [
        AIMessage(content=f"Conversation summary (tool outputs removed):\n{summary}"),
        latest_question,
    ]

def _latest_chart_images(messages: list[BaseMessage]) -> list[dict[str, str]]:
    images = []
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            break
        if not isinstance(message, ToolMessage):
            continue

        try:
            payload = json.loads(message.content)
        except json.JSONDecodeError:
            continue

        if (
            not isinstance(payload, dict)
            or payload.get("type") != "line_chart"
            or not payload.get("image_data_url")
        ):
            continue

        images.append(
            {
                "title": str(payload.get("title") or "Generated chart"),
                "explanation": str(payload.get("explanation") or ""),
                "data_url": str(payload["image_data_url"]),
            }
        )
    return list(reversed(images))


def coordinator_node(state: AgentState) -> Dict[str, Any]:
    visited_risk = getattr(state.get("compliance_report" , {}) , "summary", "") 
    visited_risk = "done"
    if not visited_risk:
        return {
            "next_step": "policy_extractor"
        }

    return {
        'next_step' : "chatting"
    }
        #system_prompt = SystemMessage(content=COORDINATOR_SYSTEM_PROMPT)

def _analytics_catalog(sectioned_schema: dict[str, Any]) -> list[dict[str, Any]]:
    catalog = []
    for section in sectioned_schema.get("sections", []):
        search_terms = [
            *section.get("aliases", []),
            *section.get("retrieval_terms", []),
        ]
        description = str(section.get("description") or "")
        if search_terms:
            description = f"{description} Common requests and terms: {', '.join(search_terms)}."
        catalog.append(
            {
                "id": section.get("id"),
                "headline": section.get("headline"),
                "description": description,
            }
        )
    return catalog


def select_analytics_sections(
    sectioned_schema: dict[str, Any], requested_ids: list[str], limit: int = 3
) -> dict[str, Any]:
    sections_by_id = {
        section.get("id"): section for section in sectioned_schema.get("sections", [])
    }
    selected_ids = []
    for section_id in requested_ids:
        if section_id in sections_by_id and section_id not in selected_ids:
            selected_ids.append(section_id)
        if len(selected_ids) == limit:
            break
    return {"sections": [sections_by_id[section_id] for section_id in selected_ids]}


def _recent_conversation(messages: list[BaseMessage], limit: int = 6) -> str:
    lines = []
    for message in messages:
        if not isinstance(message, (HumanMessage, AIMessage)):
            continue
        content = str(message.content).strip()
        if not content:
            continue
        role = "User" if isinstance(message, HumanMessage) else "Assistant"
        lines.append(f"{role}: {content}")
    return "\n".join(lines[-limit:])


def analytics_router_node(state: AgentState) -> Dict[str, Any]:
    print("[Node] analytics router started...")
    sectioned_schema = state.get("analytics_sections", {})
    catalog = _analytics_catalog(sectioned_schema)
    prompt = SystemMessage(content=f"""
    Select the analytics sections needed to answer the latest user request.
    Return zero section IDs for a non-analytics request and at most three IDs
    for an analytics request. Include every section needed for a comparison or
    follow-up. Use only exact IDs from the catalog. Benchmark and EGX mean the
    same thing. Do not answer the request and do not invent IDs.

    --- Analytics section catalog ---
    {json.dumps(catalog, ensure_ascii=False)}

    --- Recent conversation ---
    {_recent_conversation(state.get("messages", []))}
    """)
    route = analytics_router_llm.trigger_brain([prompt], AnalyticsSectionRoute)
    selected = select_analytics_sections(sectioned_schema, route.section_ids)
    return {"selected_analytics_schema": selected}


def chatting_node(state: AgentState) -> Dict[str, Any]:
    print("[Node] chatting node started...")
    messages = _normalize_provider_messages(state.get("messages", []))
    analytics_schema = json.dumps(
        state.get("selected_analytics_schema", {"sections": []}),
        ensure_ascii=False,
    )
    system_prompt = SystemMessage(content=f"""
    ---System Instructions---
    {SUPERVISOR_SYSTEM_PROMPT}\n
    Use only the selected analytics schema below to understand what portfolio analytics exist.
    Do not guess numeric analytics values from the schema. When you need an
    exact metric value, call get_analytics_value. If the metric is inside a table
    such as time_series_analysis, call get_analytics_table_column.\n
    If the user asks for a graph, chart, trend line, visual comparison, or
    a metric over time, use create_metric_line_chart with metric_names.
    Send one metric key for a single line, or multiple metric keys when the
    user asks to compare metrics in the same graph.
    Use start_date/end_date when the user asks for a date interval, or periods
    when the user asks for the latest N points. After the tool returns,
    explain the chart briefly in your final answer.\n
    ---Rule to Follow---
    the Benchmark in our case is EGX so the user may use benchmark or Egx term interchangeably.\n
    ---Selected Portfolio Analytics Schema---
    {analytics_schema}\n
    """)
    compacted_messages = _compact_history(messages, system_prompt)
    if compacted_messages is not None:
        messages = compacted_messages
    chat_messages = [system_prompt, *messages]
    print('ana chat messages')
    print('-' * 20)
    print(chat_messages)
    print('-' * 20)
    try:
        supervisor_response = supervisor_llm.chat.invoke(chat_messages)
    except Exception as exc:
        print(f"[Node] chatting tool-call failed; retrying without tools: {exc}")
        try:
            supervisor_response = AIBrain().chat.invoke(chat_messages)
        except Exception as fallback_exc:
            print(f"[Node] chatting fallback failed: {fallback_exc}")
            supervisor_response = AIMessage(
                content=(
                    "I could not complete that portfolio-agent request right now. "
                    "Please try again shortly."
                )
            )
    chart_images = _latest_chart_images(messages)
    if chart_images:
        supervisor_response = supervisor_response.model_copy(
            update={
                "additional_kwargs": {
                    **supervisor_response.additional_kwargs,
                    "images": chart_images,
                }
            }
        )
    core_message = _extract_ai_message(supervisor_response)
    if compacted_messages is not None:
        return {
            "messages": [
                RemoveMessage(id=REMOVE_ALL_MESSAGES),
                *messages,
                core_message,
            ]
        }
    return {"messages": [core_message]}


def risk_manager_node(state: AgentState) -> Dict[str, Any]:
    print("[Node] Risk Manager auditing portfolio against PDF investment policies...")
    analytics = json.dumps(state.get("portfolio_analytics", {}), indent=2)
    policies = state.get("IPS", {})
    memory_context = json.dumps(state.get("memory_context", {}), indent=2)
    
    # 2. Format system prompt dynamically with retrieved compliance mandates
    compliance_mandates = json.dumps(policies, indent=2)
    formatted_system_prompt = RISK_MANAGER_SYSTEM_PROMPT.format(compliance_mandates=compliance_mandates)
    system_prompt = SystemMessage(content=formatted_system_prompt)
    
    # Prepare the raw metrics to evaluate
    eval_text = f"""
    Evaluate the following Portfolio Analytics against Investment Policy Statement (IPS) guidelines:
    
    --- Investment Policy Statement (IPS) guidelines ---
    {compliance_mandates}
    
    --- PORTFOLIO ANALYTICS TO AUDIT ---
    {analytics}

    --- MEMORY CONTEXT ---
    {memory_context}
  
    """
    
    audit_msg = HumanMessage(content=eval_text)
    
    # Perform strict compliance review
    report = risk_manager_llm.trigger_brain([system_prompt, audit_msg], ComplianceReport)
    
    # Record report to state and route back to coordinator
    return {
        "compliance_report": report,
    }


def policy_extractor_node(state: AgentState) -> Dict[str, Any]:
    print("[Node] Policy Extractor extracting policies from PDF...")
    feedback = state.get("evaluator_feedback", {})  
    IPS = state.get("IPS", {})
    source_ips = state.get("IPS_source_text", "")
    full_ips , policies = retrieve_pdf_policy(full_ips_text = source_ips ,policy_extraction=IPS, EvaluationFeedback=feedback)
    return {
        "IPS": policies,
        "IPS_source_text": full_ips,
        "max_iter" : state.get("max_iter", 0) + 1
    }


def audit_extractor_node(state: AgentState) -> Dict[str, Any]:
    print("[Node] Policy Extractor Auditor evaluating extracted policies...")
    IPS = json.dumps(state.get("IPS", {}), indent=2)
    IPS_source_text = state.get("IPS_source_text", "")
    formatted_system_prompt = POLICY_EXTRACTOR_AUDITOR_EVAL_PROMPT.format(ips_summary= IPS_source_text , policy_extraction=IPS)
    system_prompt = SystemMessage(content=formatted_system_prompt)
    evaluator_feedback = policy_extractor_auditor_llm.trigger_brain([system_prompt] , EvaluatorFeedback)
    return {
        "evaluator_feedback": evaluator_feedback
    }
    
    
