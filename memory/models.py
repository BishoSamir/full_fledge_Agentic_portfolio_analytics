from typing import List, Optional
from pydantic import BaseModel, Field 

class SemanticFact(BaseModel):
    entity: str = Field(description="The noun/subject (e.g., 'User', 'Company X', 'Python').")
    attribute: str = Field(description="The permanent attribute or link (e.g., 'works_at', 'hates_tool').")
    value: str = Field(description="The factual value and description if provided.")
    context_tags: List[str] = Field(
        default_factory=list,
        description="Reusable retrieval tags for matching this fact to future user queries."
    )
    retrieval_questions: List[str] = Field(
        default_factory=list,
        description="Natural questions a future user query might ask when this fact should be recalled."
    )
    confidence: Optional[float] = Field(
        default=None,
        description="Confidence from 0.0 to 1.0 that this is stable semantic knowledge."
    )

class SemanticExpertOutput(BaseModel):
    facts: List[SemanticFact] = Field(description="List of permanent factual updates.")


class ProceduralRule(BaseModel):
    trigger_condition: str = Field(description="When this behavioral constraint must be active.")
    rule_instruction: str = Field(description="Direct operational command on tone, format, or constraint.")
    retrieval_questions: List[str] = Field(
        default_factory=list,
        description="Natural questions or situations that should retrieve this behavioral rule."
    )
    rationale: Optional[str] = Field(
        default=None,
        description="Brief reason this rule improves future interactions."
    )
    source_feedback: Optional[str] = Field(
        default=None,
        description="The user correction, observed success, or failure pattern that created this rule."
    )
    importance: Optional[int] = Field(
        default=None,
        description="Priority from 1 to 10 for retaining this rule during consolidation."
    )

class ProceduralExpertOutput(BaseModel):
    rules: List[ProceduralRule] = Field(description="List of behavioral and stylistic system adjustments.")


class EpisodicLog(BaseModel):
    context_tags: List[str] = Field(
        default_factory=list,
        description="Two to four reusable tags that help retrieve similar future conversations."
    )

    retrieval_questions: List[str] = Field(
        default_factory=list,
        description="Natural questions a future query might ask when this episode is relevant."
    )

    conversation_summary: Optional[str] = Field(
        default=None,
        description="One compact sentence describing what the conversation accomplished."
    )

    what_worked: Optional[str] = Field(
        default=None,
        description="Most useful strategy or interaction pattern to reuse in similar future sessions."
    )

    what_to_avoid: Optional[str] = Field(
        default=None,
        description="Most important pitfall or ineffective behavior to avoid in similar future sessions."
    )

    goal: str = Field(
        ...,
        description="Infer the user's underlying objective at the start of the conversation, even if not explicitly stated."
    )

    outcome: str = Field(
        ...,
        description="Infer the final state of the session based on the conversation outcome, including partial success, resolution, or remaining issues."
    )

    issues: Optional[List[str]] = Field(
        default=None,
        description="Infer key blockers, errors, misunderstandings, or friction points even if they were not explicitly labeled as problems."
    )
