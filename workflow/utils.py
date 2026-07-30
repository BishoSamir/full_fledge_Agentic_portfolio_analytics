import os
import fitz  # PyMuPDF
import json
from typing import Any
from langchain_core.messages import SystemMessage
from pydantic import BaseModel, Field
from workflow.models import PolicyExtraction , EvaluatorFeedback
from workflow.prompts import POLICY_EXTRACTOR_SYSTEM_PROMPT
from workflow.llm_gateway import LLMGateway, LLMGatewayError
policy_extractor_llm = LLMGateway()
analytics_schema_llm = LLMGateway()


class AnalyticsSchemaEntry(BaseModel):
    """Retrieval-oriented description of one observed analytics key."""

    key: str = Field(description="Exact, case-sensitive analytics key copied unchanged from the input.")
    type: str = Field(description="Observed type label copied from the input: number, text, list, table, object, boolean, null, or unknown.")
    description: str = Field(description="Concise explanation of the metric's subject, scope, time basis, and unit when those are supported by its key or columns.")
    columns: list[str] = Field(default_factory=list, description="Exact input column names for a table; otherwise return an empty array.")

class summarySchema(BaseModel):
    """Compact topical summary of a set of analytics descriptions."""

    schema_summary: str = Field(description="One concise, non-redundant summary of the analytics topics and scopes represented; do not mention values.")

class AnalyticsSchema(BaseModel):
    """Complete schema documentation for the supplied analytics-key batch."""

    entries: list[AnalyticsSchemaEntry] = Field(description="Exactly one entry for every supplied key, preserving the input order and exact key/type/column text.")


def analytics_value_type(value: Any) -> str:
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, (int, float)):
        return "number"
    if isinstance(value, str):
        return "text"
    if isinstance(value, list):
        if value and all(isinstance(item, dict) for item in value[:3]):
            return "table"
        return "list"
    if isinstance(value, dict):
        return "object"
    if value is None:
        return "null"
    return 'unknown'


def collect_analytics_key_shapes(analytics: dict[str, Any]) -> list[dict[str, Any]]:
    shapes = []
    for key, value in analytics.items():
        entry = {
            "key": key,
            "type": analytics_value_type(value),
        }

        if isinstance(value, list):
            entry['columns'] = []
            if value and all(isinstance(item, dict) for item in value[:5]):
                entry["columns"] = list(value[0].keys()) if value[0] else []
    
        shapes.append(entry)
    return shapes


def chunk_items(items: list[dict[str, Any]], chunk_size: int = 10) -> list[list[dict[str, Any]]]:
    chunks = []
    for start in range(0, len(items), chunk_size):
        chunks.append(items[start:start + chunk_size])
    return chunks

def remove_explainations_from_schema_entries(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    descriptions = set()
    filterd_entries = []
    current_entry = {}
    for entry in entries:
        current_entry['key'] = entry.get("key")
        current_entry['type'] = entry.get("type")
        current_entry['columns'] = entry.get("columns", [])
        filterd_entries.append(current_entry)
        descriptions.add(entry.get("description", ""))
        current_entry = {}
    return filterd_entries , descriptions

def summarize_descriptions(descriptions: set[str]) -> str:
    if not descriptions:
        return ""
    
    summary_prompt = SystemMessage(content=f"""
    Summarize the supplied portfolio-analytics descriptions for another LLM's
    retrieval catalog. State the distinct analytics topics, scopes (portfolio or
    EGX benchmark), and time bases represented. Remove repetition. Do not invent
    metrics, values, units, or relationships. Return one compact summary only.

    ANALYTICS DESCRIPTIONS
    {", ".join(list(descriptions))}
    """)
    
    summary = analytics_schema_llm.invoke_structured(
        [summary_prompt],
        summarySchema,
    )
    return "schema_summary:\n " + summary.schema_summary.strip()

def build_llm_analytics_schema_generator(analytics: dict[str, Any]) -> list[dict[str, Any]]:
    key_shapes = collect_analytics_key_shapes(analytics)
    schema_entries = []

    for key_shape_batch in chunk_items(key_shapes, chunk_size=10):
        schema_prompt = SystemMessage(content=f"""
        Document the supplied portfolio-analytics key shapes for another LLM that
        must choose the correct retrieval tool and exact key.

        REQUIREMENTS
        - Return exactly one entry per input item, in input order.
        - Copy `key`, observed `type`, and all `columns` exactly, including case.
        - Write a compact, search-friendly description of what the key represents.
          Distinguish portfolio from EGX benchmark, point-in-time from time series,
          and daily/monthly/rolling scope when the key or columns support it.
        - Mention a unit only when it is unambiguously implied. If meaning is
          uncertain, describe it conservatively instead of guessing.
        - Never include, estimate, or imply metric values. Never invent a key,
          column, calculation, relationship, or business definition.
        - Output only the AnalyticsSchema structure.

        OBSERVED ANALYTICS KEY SHAPES
        {json.dumps(key_shape_batch, indent=2, default=str)}
        """)

        schema = analytics_schema_llm.invoke_structured(
            [schema_prompt],
            AnalyticsSchema,
        )
        for entry in schema.entries:
            schema_entries.append(entry.model_dump())
#     filtered_entries , descriptions = remove_explainations_from_schema_entries(schema_entries)
#     final_descrtiption = summarize_descriptions(descriptions)
#     str_entries = json.dumps(filtered_entries, indent=2, default=str)
#     final_schema = """
#     --- Final Analytics Schema ---
#     {str_entries}\n\n
#     --- Schema Summary ---
#     {final_descrtiption}
# """
#     final_schema = final_schema.format(str_entries=str_entries, final_descrtiption=final_descrtiption)
#     print(final_schema)
    return schema_entries


def build_analytics_schema_summary(
    analytics: dict[str, Any]
) -> dict[str, Any]:
    entries = build_llm_analytics_schema_generator(analytics)
    return {
        "entries": entries,
    }


def tokenize_text(value: str) -> set[str]:
    normalized = value.lower()
    for char in "()/[]{}.,:-_":
        normalized = normalized.replace(char, " ")
    return {token for token in normalized.split() if token}

def retrieve_pdf_policy(
    full_ips_text: str,
    policy_extraction: PolicyExtraction,
    EvaluationFeedback: EvaluatorFeedback,
    pdf_path: str = "data/investment_policy.pdf",
    preferred_model: str | None = None,
    session_id: str | None = None,
):
    """
    Parses the full Investment Policy Statement (IPS) PDF using PyMuPDF,
    passes the full text to LLM to extract all key points/policies in dictionary format {policy: rule}.
    """
    if not os.path.exists(pdf_path):
        return {"Warning": "Investment Policy Statement PDF not found."}
    
    try:
        EvaluationFeedback = EvaluationFeedback.model_dump_json(indent=2)
    except Exception as e:
        EvaluationFeedback = json.dumps(EvaluationFeedback  , indent = 2)
    
    try:
        full_text = full_ips_text or ""
        if not full_text:
            doc = fitz.open(pdf_path)
            full_text = ""
            for page in doc:
                full_text += page.get_text() + "\n"
        
        full_input_format = SystemMessage(content=f"""
        {POLICY_EXTRACTOR_SYSTEM_PROMPT}

        The source IPS is authoritative. The prior extraction is only a draft,
        and evaluator feedback only identifies items to re-check. Produce a
        complete replacement extraction: preserve every correct rule, repair all
        source-supported issues, and do not add anything based on feedback alone.

        PRIOR EXTRACTION (MAY BE EMPTY OR INCORRECT)
        {json.dumps(policy_extraction , indent=2)}

        EVALUATOR FEEDBACK (MAY BE EMPTY)
        {EvaluationFeedback}

        COMPLETE IPS SOURCE TEXT
        {full_text}
        """)
        
        extracted = policy_extractor_llm.invoke_structured(
            [full_input_format],
            PolicyExtraction,
            preferred_model=preferred_model,
            session_id=session_id,
        )
        
        return full_text , extracted.policies
            
    except LLMGatewayError:
        raise
    except Exception as e:
        print('ana error ...')
        print(e)
        return {"Error": f"Failed to extract PDF policy: {str(e)}"}
