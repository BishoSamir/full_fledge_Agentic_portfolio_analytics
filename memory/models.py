from typing import List, Optional
from pydantic import BaseModel, Field 

class SemanticFact(BaseModel):
    """One atomic, durable fact explicitly supported by the conversation."""

    entity: str = Field(
        description="Canonical subject of the fact, such as 'User', a project, company, person, product, or ticker."
    )
    attribute: str = Field(
        description="Concise relationship or property that makes the fact unambiguous, such as 'role', 'uses', 'risk_preference', or 'project_name'."
    )
    value: str = Field(
        description="Self-contained factual value grounded in the transcript; exclude guesses, temporary states, and response-format instructions."
    )
    context_tags: List[str] = Field(
        default_factory=list,
        description="Two to five concise entity/domain tags that a future query about this fact is likely to contain."
    )
    retrieval_questions: List[str] = Field(
        default_factory=list,
        description="Three to five distinct, natural-language future queries for which recalling this exact fact would improve the answer."
    )
    confidence: Optional[float] = Field(
        default=None,
        description="Evidence confidence from 0.0 to 1.0; use None when durability or support cannot be calibrated reliably."
    )

class SemanticExpertOutput(BaseModel):
    """Durable factual memories extracted from one conversation."""

    facts: List[SemanticFact] = Field(
        description="Atomic, non-duplicate durable facts supported by the transcript; return [] when none qualify."
    )


class ProceduralRule(BaseModel):
    """One reusable user-specific instruction governing future assistant behavior."""

    trigger_condition: str = Field(
        description="Specific future situation in which this rule applies, including scope and exceptions when stated."
    )
    rule_instruction: str = Field(
        description="Self-contained imperative describing exactly how the assistant should respond, format, or execute the recurring workflow."
    )
    retrieval_questions: List[str] = Field(
        default_factory=list,
        description="Three to five distinct future user requests or situations that should activate this rule."
    )
    rationale: Optional[str] = Field(
        default=None,
        description="Brief transcript-grounded reason the rule improves future interactions; use None if not inferable."
    )
    source_feedback: Optional[str] = Field(
        default=None,
        description="Concise user instruction or correction that supports the rule; do not invent feedback."
    )
    importance: Optional[int] = Field(
        default=None,
        description="Retention priority from 1 (minor preference) to 10 (explicit, repeated, or critical constraint); use None if unclear."
    )

class ProceduralExpertOutput(BaseModel):
    """Reusable behavioral rules extracted from one conversation."""

    rules: List[ProceduralRule] = Field(
        description="Non-duplicate, future-relevant user instructions or corrections; return [] when no reusable rule is supported."
    )


class EpisodicLog(BaseModel):
    """Evidence-grounded record of what happened and was learned in one session."""

    context_tags: List[str] = Field(
        default_factory=list,
        description="Two to four specific task, domain, or problem-pattern tags useful for finding analogous future situations."
    )

    retrieval_questions: List[str] = Field(
        default_factory=list,
        description="Three to five natural future queries or situations for which this episode's outcome or lesson would be useful."
    )

    conversation_summary: Optional[str] = Field(
        default=None,
        description="One evidence-grounded sentence describing the session's task and result; use None only when no coherent episode exists."
    )

    what_worked: Optional[str] = Field(
        default=None,
        description="Most effective demonstrated strategy to reuse in an analogous situation; use None when success evidence is absent."
    )

    what_to_avoid: Optional[str] = Field(
        default=None,
        description="Most important demonstrated pitfall to avoid in an analogous situation; use None when no pitfall is supported."
    )

    goal: str = Field(
        ...,
        description="User's session objective, inferred conservatively from the transcript without adding unstated requirements."
    )

    outcome: str = Field(
        ...,
        description="Actual end state: completed, partially completed, unresolved, or failed, with the concrete result and any remaining work."
    )

    issues: Optional[List[str]] = Field(
        default=None,
        description="Transcript-supported blockers, errors, misunderstandings, or friction points; use None when no issue is evident."
    )
