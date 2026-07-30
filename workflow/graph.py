from langgraph.graph import StateGraph, START, END
from workflow.models import AgentState
from workflow.nodes import analytics_router_node, coordinator_node, risk_manager_node , policy_extractor_node , audit_extractor_node , chatting_node
from workflow.tools import supervisor_tools
from langgraph.prebuilt import ToolNode

def route_coordinator(state: AgentState) -> str:
    """
    Evaluates the coordinator's next_step state to determine the transition path.
    """
    next_step = state.get("next_step")
    if next_step == "policy_extractor":
        return "policy_extractor"
    if next_step == "risk_manager":
        return "risk_manager"
    return "analytics_router"

def route_audit_extractor(state: AgentState) -> str:
    """
    Evaluates the policy_extractor's next_step state to determine the transition path.
    """
    feedback = state.get("evaluator_feedback")
    success = feedback.is_acceptable
    max_iter = state.get("max_iter", 0)
    if success or max_iter >= 1:
        return "risk_manager"
    return "policy_extractor"

def use_tools(state : AgentState) -> str:
    last_message = state['messages'][-1]
    if hasattr(last_message, "tool_calls") and len(last_message.tool_calls) > 0:
        return 'tools'
    else:
        return END

# Initialize the StateGraph
workflow = StateGraph(AgentState)

# Register the specialized agent nodes
workflow.add_node("coordinator", coordinator_node)
workflow.add_node('chatting' , chatting_node)
workflow.add_node('analytics_router', analytics_router_node)
workflow.add_node('tools' , ToolNode(tools=supervisor_tools))
workflow.add_node("risk_manager", risk_manager_node)
workflow.add_node("policy_extractor", policy_extractor_node)
workflow.add_node("audit_extractor", audit_extractor_node)
# Set the start of the workflow
workflow.add_edge(START, "coordinator")


# Add conditional routing from the coordinator
workflow.add_conditional_edges(
    "coordinator",
    route_coordinator,
    {
        "policy_extractor": "policy_extractor",
        "risk_manager": "risk_manager",
        "analytics_router" : "analytics_router"
    }
)

workflow.add_edge("analytics_router", "chatting")

workflow.add_conditional_edges(
    "chatting",
    use_tools,
    {
        "tools": "tools",
        END : END
    }
)

workflow.add_edge("tools", "chatting")

workflow.add_edge('policy_extractor',"audit_extractor")

# Add conditional routing from the policy_extractor
workflow.add_conditional_edges(
    "audit_extractor",
    route_audit_extractor,
    {
        "policy_extractor": "policy_extractor",
        "risk_manager": "risk_manager"
    }
)
workflow.add_edge("risk_manager", "coordinator")


# Compile the graph. Diagram rendering is intentionally not performed at import
# time because workflow execution must not depend on the external Mermaid API.
app = workflow.compile()
