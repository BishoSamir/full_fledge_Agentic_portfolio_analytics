from typing import Annotated, List, TypedDict, Union, Optional , Any , Literal
from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

class PolicyExtraction(BaseModel):
    """Complete, source-grounded IPS rules keyed by a unique policy name."""

    policies: dict[str, str] = Field(default={} , 
        description=(
            "All enforceable Investment Policy Statement rules as unique, descriptive "
            "policy-name keys mapped to self-contained rule text. Preserve every stated "
            "threshold, unit, scope, qualifier, exception, and exclusion; use an empty "
            "dictionary only when the source contains no enforceable rules."
        )
    )

class CriticalIssue(BaseModel):
    """One material discrepancy between an extracted policy and the source IPS."""

    policy: str = Field(description="The affected IPS policy or constraint, named specifically.")
    issue: str = Field(
        description="Source-grounded description of the omission or error in no more than 25 words."
    )
    severity: Literal["HIGH", "MEDIUM", "LOW"] = Field(
        description=(
            "HIGH for a missing or wrong core rule, threshold, or exclusion; MEDIUM "
            "for a material qualifier, scope, or exception error; LOW for a minor "
            "non-critical accuracy or clarity issue."
        )
    )
    extractor_value: str = Field(
        description="The extractor's relevant text exactly enough to diagnose the error; use 'MISSING' when absent."
    )
    expected_value: str = Field(
        description="The correct rule or detail supported by the source IPS."
    )

class EvaluatorFeedback(BaseModel):
    """Audit result for an IPS policy extraction."""

    is_acceptable: bool = Field(
        default = False,
        description=(
            "True only when every material policy, numeric limit, scope, qualifier, "
            "exception, and exclusion is captured accurately; otherwise false."
        ),
    )
    critical_issues: list[CriticalIssue] = Field(
        default_factory=list,
        description=(
            "Every material extraction discrepancy as a CriticalIssue object. Return "
            "an empty array when is_acceptable is true; never return prose or strings "
            "in this array."
        ),
    )

class ComplianceFinding(BaseModel):
    """Compliance result for one applicable IPS policy or constraint."""

    policy: str = Field(
        description=(
            "Unique, descriptive name of the Investment Policy Statement rule "
            "being evaluated. Preserve the policy's original meaning and scope."
        )
    )

    category: str = Field(
        description=(
            "General policy grouping, such as concentration, liquidity, leverage, "
            "performance, exclusions, cash, ESG, turnover, or counterparty risk. "
            "Use a concise new category when no existing category fits."
        )
    )

    status: Literal["BREACH", "WARNING", "PASS", "UNASSESSED"] = Field(
        description=(
            "Evaluation result: BREACH when evidence violates the policy; WARNING "
            "when the portfolio is close to a limit; PASS when evaluated evidence "
            "satisfies the policy; UNASSESSED when required evidence is unavailable "
            "or incomparable."
        )
    )

    severity: Literal["HIGH", "MEDIUM", "LOW"] | None = Field(
        default=None,
        description=(
            "Materiality of a BREACH or WARNING. HIGH indicates significant policy "
            "or portfolio risk, MEDIUM indicates a material issue requiring review, "
            "and LOW indicates a minor warning. Use None for PASS unless needed."
        )
    )

    observed_value: str | None = Field(
        default=None,
        description=(
            "Exact portfolio value, exposure, holding, ratio, or condition used in "
            "the evaluation, including units and measurement period when available. "
            "Use None when the required evidence is missing."
        )
    )

    expected_value: str | None = Field(
        default=None,
        description=(
            "Exact IPS requirement against which the portfolio was evaluated, "
            "including threshold direction, limit, range, unit, scope, qualifiers, "
            "and exceptions. Use None only when the source policy is unclear."
        )
    )

    evidence: str | None = Field(
        default=None,
        description=(
            "Concise reference to the analytics fields, holdings, or other supplied "
            "data supporting the result. For UNASSESSED findings, identify the exact "
            "evidence that is missing or incompatible."
        )
    )




class ComplianceReport(BaseModel):
    """General, evidence-grounded audit of the portfolio against all IPS rules."""

    is_compliant: bool = Field(
        default=False,
        description=(
            "True only when every applicable IPS policy has been evaluated and no "
            "BREACH exists. False when a BREACH exists or missing evidence prevents "
            "full compliance from being established. WARNING alone does not make "
            "the portfolio non-compliant."
        )
    )

    findings: list[ComplianceFinding] = Field(
        default_factory=list,
        description=(
            "One structured finding for every applicable IPS policy evaluated. "
            "Support any policy category without forcing findings into predefined "
            "violation fields. Return an empty list only when no applicable policies "
            "are available."
        )
    )

    summary: str = Field(
        default="",
        description=(
            "Concise executive conclusion with overall compliance status, the most "
            "material breaches and warnings, and any policies that could not be "
            "assessed because evidence was missing."
        )
    )

class AgentState(TypedDict): 
    user_id: str = Field(default="", description="Stable user identifier associated with memory retrieval.")
    session_id: str = Field(default="", description="Identifier for the current API conversation session.")
    wallet_id: str = Field(default="MASR41", description="Portfolio wallet identifier for the analytics in this state.")
    llm_model_id: str = Field(default="", description="Configured OpenRouter model preferred for every LLM call in this session.")
    messages: Annotated[List[AnyMessage], add_messages]
    # portfolio_holdings: dict[str, Any] = Field(default={} , description="The portfolio holdings data.")
    portfolio_analytics : dict[str , Any] = Field(default={} , description="Current computed analytics values for the active wallet.")
    analytics_schema: dict[str, Any] = Field(default={} , description="Compact catalog of exact analytics keys, types, and table columns; it contains no authoritative values.")
    analytics_sections: dict[str, Any] = Field(default={} , description="Complete sectioned analytics catalog available to the routing step.")
    selected_analytics_schema: dict[str, Any] = Field(default={} , description="Smallest relevant analytics-schema subset selected for the latest request.")
    compliance_report: ComplianceReport = Field(default={} , description="Most recently generated IPS compliance audit for the active portfolio.")
    compliance_review_ready: bool = Field(default=False, description="Whether the active wallet has a current persisted compliance report for its present analytics and the shared IPS.")
    IPS : PolicyExtraction = Field(default={} , description="Source-grounded policy rules extracted from the Investment Policy Statement.")
    IPS_source_text:str = Field(default="" , description="Complete source text used to extract and audit the IPS rules.")
    evaluator_feedback : EvaluatorFeedback = Field(default={} , description="Latest audit of the current IPS extraction.")
    max_iter : int = Field(default = 0 , description="Number of policy-extraction refinement iterations completed.")
    next_step: Literal['chatting' , 'policy_extractor', 'risk_manager'] = Field(default='policy_extractor' , description="Workflow route: answer the user, extract the shared IPS, or review the active wallet.")


class SupervisorResponse(BaseModel):
    """Final user-facing response from the portfolio coordinator."""

    response: str = Field(
        default="",
        description="Direct, evidence-grounded answer to the user's latest request, without tool-process narration."
    )


class AnalyticsSectionRoute(BaseModel):
    """Minimal analytics-catalog route for the latest request."""

    section_ids: list[str] = Field(
        default_factory=list,
        description=(
            "Zero to three unique, exact section IDs from the supplied catalog. "
            "Return [] for non-analytics requests; otherwise include only sections "
            "needed to answer the latest request in context."
        ),
    )
    
