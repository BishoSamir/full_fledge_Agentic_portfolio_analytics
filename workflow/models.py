from typing import Annotated, List, TypedDict, Union, Optional , Any , Literal
from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

class PolicyExtraction(BaseModel):
    policies: dict[str, str] = Field(default={} , 
        description="A dictionary of policies and rules, e.g. {'Single Asset Limit': 'No single equity holding...'}"
    )

class CriticalIssue(BaseModel):
    policy: str = Field(description="The name of the policy.")
    issue: str = Field(description="A concise description of the issue (max 25 words).")
    severity: Literal["HIGH", "MEDIUM", "LOW"] = Field(description="The severity of the issue.")
    extractor_value: str = Field(description="The value found in the extractor.")
    expected_value: str = Field(description="The expected value from the IPS.")

class EvaluatorFeedback(BaseModel):
    is_acceptable: bool = Field(default = False , description="True if the all policies extracted successfully.")
    critical_issues: list[CriticalIssue] = Field(default_factory=list, description="List of critical issues found in the extractor output. Always return an array of CriticalIssue objects, even if only one violation exists.")

class ComplianceReport(BaseModel):
    is_compliant: bool = Field(default=False , description="True if the portfolio complies with all IPS rules, False otherwise.")
    single_stock_violations: list[str] = Field(default_factory=list, description="List of warnings/violations regarding the single asset limit. Always return an array of strings, even if only one violation exists.")
    sector_violations: list[str] = Field(default_factory=list, description="List of warnings/violations regarding the sector limit. Always return an array of strings, even if only one violation exists.")
    sharpe_violations: list[str] = Field(default_factory=list, description="List of warnings/violations regarding the minimum sharpe ratio. Always return an array of strings, even if only one violation exists.")
    exclusion_violations: list[str] = Field(default_factory=list, description="List of warnings/violations regarding exclusions. Always return an array of strings, even if only one violation exists.")
    cash_violations: str | None= Field(default=None, description="warning/violation regarding the minimum cash buffer.")
    summary: str = Field(default = "" , description="A concise executive summary from the Risk Manager assessing the portfolio's compliance state.")

class AgentState(TypedDict): 
    user_id: str = Field(default="", description="Current user/session id used to isolate vector memories.")
    session_id: str = Field(default="", description="Current API session id.")
    wallet_id: str = Field(default="MASR41", description="Wallet whose analytics are scoped to this session.")
    messages: Annotated[List[AnyMessage], add_messages]
    # portfolio_holdings: dict[str, Any] = Field(default={} , description="The portfolio holdings data.")
    portfolio_analytics : dict[str , Any] = Field(default={} , description="The portfolio analytics data.")
    analytics_schema: dict[str, Any] = Field(default={} , description="Compact schema for portfolio analytics keys and table columns.")
    analytics_sections: dict[str, Any] = Field(default={} , description="Full sectioned analytics schema held in backend state.")
    selected_analytics_schema: dict[str, Any] = Field(default={} , description="Analytics sections selected for the current user request.")
    compliance_report: ComplianceReport = Field(default={} , description="The compliance report.")
    IPS : PolicyExtraction = Field(default={} , description="The extracted policies from the IPS.")
    IPS_source_text:str = Field(default="" , description="The source text of the IPS.")
    evaluator_feedback : EvaluatorFeedback = Field(default={} , description="The evaluator feedback.")
    max_iter : int = Field(default = 0 , description="Maximum Number of iterations it took to update extracted policies until acceptable.")
    next_step: Literal['chatting' , 'policy_extractor'] = Field(default='policy_extractor' , description="The next step in the workflow.")


class SupervisorResponse(BaseModel):
    response: str = Field(
        default="",
        description="A direct response to the user."
    )


class AnalyticsSectionRoute(BaseModel):
    section_ids: list[str] = Field(
        default_factory=list,
        description="Zero to three analytics section IDs relevant to the user's request.",
    )
    
