import json
import re

from langchain_core.messages import ToolMessage



def extract_retrieved_sources(messages: list) -> dict:

    sources = {}

    for message in messages:

        if not isinstance(message, ToolMessage):
            continue

        if message.name != "retrieve_knowledge":
            continue

        if getattr(message, "status", None) == "error":
            continue

        try:
            records = json.loads(message.content)
        except (json.JSONDecodeError, TypeError):
            continue

        if not isinstance(records, list):
            continue

        for record in records:
            if isinstance(record, dict) and "chunk_id" in record:
                sources[record["chunk_id"]] = record

    return sources

def validate_agent_citations(
    answer: str,
    messages: list
) -> dict:

    sources = extract_retrieved_sources(messages)

    cited_ids = set(
        re.findall(
            r"\bsklearn_[a-zA-Z0-9_]+#\d+\b",
            answer
        )
    )

    available_ids = set(sources.keys())

    valid_ids = cited_ids.intersection(available_ids)
    invalid_ids = cited_ids.difference(available_ids)

    return {
        "cited_chunk_ids": sorted(cited_ids),
        "valid_chunk_ids": sorted(valid_ids),
        "invalid_chunk_ids": sorted(invalid_ids),
        "retrieved_chunk_ids": sorted(available_ids),
        "citation_count": len(cited_ids),
        "citations_valid": not invalid_ids
    }
