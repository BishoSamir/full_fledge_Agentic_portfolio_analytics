import os
import fitz  # PyMuPDF
import json
from typing import Any
from langchain_core.messages import SystemMessage
from pydantic import BaseModel, Field
from workflow.models import PolicyExtraction , EvaluatorFeedback
from workflow.prompts import POLICY_EXTRACTOR_SYSTEM_PROMPT
from workflow.brain import AIBrain
policy_extractor_llm = AIBrain()
analytics_schema_llm = AIBrain()


class AnalyticsSchemaEntry(BaseModel):
    key: str = Field(description="Exact analytics key name.")
    type: str = Field(description="Short type label such as number, text, list, table, object, boolean, or null.")
    description: str = Field(description="Short human-readable explanation of what this analytics key represents.")
    columns: list[str] = Field(default_factory=list, description="Columns if this key is table-like.")

class summarySchema(BaseModel):
    schema_summary: str = Field(description="Concise summary of the analytics schema, capturing the essence of the explanations for the keys.")

class AnalyticsSchema(BaseModel):
    entries: list[AnalyticsSchemaEntry] = Field(description="Compact analytics schema entries.")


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
    You are summarizing a set of short human-readable explanations for analytics keys.
    Produce a concise summary that captures the essence of these explanations.

    --- Descriptions ---
    {", ".join(list(descriptions))}
    """)
    
    summary = analytics_schema_llm.trigger_brain([summary_prompt] , summarySchema)
    return "schema_summary:\n " + summary.schema_summary.strip()

def build_llm_analytics_schema_generator(analytics: dict[str, Any]) -> list[dict[str, Any]]:
    key_shapes = collect_analytics_key_shapes(analytics)
    schema_entries = []

    for key_shape_batch in chunk_items(key_shapes, chunk_size=10):
        schema_prompt = SystemMessage(content=f"""
        You are documenting a portfolio analytics JSON schema for another LLM.

        You will receive analytics keys, observed shapes, and table
        columns. Do not invent values. Do not include metric values. Produce a
        compact schema that explains what each key likely represents.

        Keep descriptions short and practical to make it easier for the other LLM to retrieve it when the user asked for it. Preserve exact key names.
        

        --- Analytics key shapes ---
        {json.dumps(key_shape_batch, indent=2, default=str)}
        """)

        schema = analytics_schema_llm.trigger_brain([schema_prompt], AnalyticsSchema)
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

def retrieve_pdf_policy(full_ips_text: str ,policy_extraction:PolicyExtraction,EvaluationFeedback : EvaluatorFeedback , pdf_path: str = "data/investment_policy.pdf"):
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
        
        --- Extracted Policies if exist---
        {json.dumps(policy_extraction , indent=2)}

        --- current extraction evaluation and feedback to be included if exist---
        {EvaluationFeedback}
        
        --- full text of PDF policy---
        {full_text}
        """)
        
        extracted = policy_extractor_llm.trigger_brain([full_input_format] , PolicyExtraction)
        
        return full_text , extracted.policies
            
    except Exception as e:
        print('ana error ...')
        print(e)
        return {"Error": f"Failed to extract PDF policy: {str(e)}"}
