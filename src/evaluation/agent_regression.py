import json

from pathlib import Path
from time import perf_counter

from langchain_core.messages import (
    HumanMessage,
    AIMessage,
    ToolMessage
)

from src.agent.validation import (
    validate_agent_citations
)

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.errors import GraphRecursionError

from src.experiments.store import ExperimentStore
from src.experiments.analytics import ExperimentAnalytics
from src.retrieval.sparse import BM25Retriever
from src.retrieval.dense import DenseRetriever
from src.retrieval.hybrid import HybridRetriever
from src.agent.tools import create_tools
from src.agent.graph import build_agent

EVAL_DIR = Path("data/evaluation")
REGRESSION_IDS = {
    "AGT-006",
    "AGT-010",
    "AGT-013"
}

def extract_execution_trace(messages: list) -> dict:

    tool_calls = []
    tool_results = []
    llm_invocations = 0

    for message in messages:

        if isinstance(message, AIMessage):

            llm_invocations += 1

            for call in message.tool_calls:
                tool_calls.append({
                    "name": call["name"],
                    "args": call["args"],
                    "id": call["id"]
                })

        elif isinstance(message, ToolMessage):

            content = message.content

            if isinstance(content, str):
                try:
                    content = json.loads(content)
                except json.JSONDecodeError:
                    pass

            tool_results.append({
                "name": message.name,
                "tool_call_id": message.tool_call_id,
                "status": getattr(
                    message, "status", "unknown"
                ),
                "content": content
            })

    return {
        "tool_calls": tool_calls,
        "tool_results": tool_results,
        "tool_call_count": len(tool_calls),
        "llm_invocations": llm_invocations
    }

def evaluate_tool_coverage(
    expected_tools: list[str],
    tool_calls: list[dict]
) -> dict:

    expected = set(expected_tools)

    actual = {
        call["name"]
        for call in tool_calls
    }

    matched = expected & actual
    missing = expected - actual
    additional = actual - expected

    return {
        "expected_tools": sorted(expected),
        "actual_tools": sorted(actual),
        "matched_tools": sorted(matched),
        "missing_tools": sorted(missing),
        "additional_tools": sorted(additional),

        "expected_tool_coverage": (
            len(matched) / len(expected)
            if expected else None
        ),

        "all_expected_tools_called": (
            not missing if expected else None
        )
    }
    
def evaluate_question(agent, record: dict) -> dict:

    start = perf_counter()

    result = agent.invoke(
        {
            "messages": [
                HumanMessage(content=record["query"])
            ]
        },
        config={"recursion_limit": 12}
    )

    elapsed = perf_counter() - start

    messages = result["messages"]

    answer = messages[-1].text

    trace = extract_execution_trace(messages)

    tool_coverage = evaluate_tool_coverage(
        record["expected_tools"],
        trace["tool_calls"]
    )

    citation_validation = validate_agent_citations(
        answer,
        messages
    )

    cited = citation_validation["cited_chunk_ids"]
    valid = citation_validation["valid_chunk_ids"]

    citation_validity = (
        len(valid) / len(cited)
        if cited else None
    )

    return {
        **record,

        "generated_answer": answer,

        "execution_trace": trace,
        "tool_coverage": tool_coverage,

        "citation_validation": citation_validation,
        "citation_validity": citation_validity,
        "citation_present": bool(cited),

        "latency_seconds": elapsed,

        "manual_evaluation": {
            "tool_selection_correct": None,
            "argument_accuracy": None,
            "numerical_correctness": None,
            "answer_correctness": None,
            "groundedness": None,
            "task_success": None,
            "failure_type": None,
            "notes": None
        }
    }
    
def run_evaluation(agent):

    dataset_path = EVAL_DIR / "agent_eval.json"
    output_path = EVAL_DIR / "agent_regression_results.json"

    with dataset_path.open(
        "r", encoding="utf-8"
    ) as file:
        questions = json.load(file)
        
    questions = [
        question for question in questions
        if question["query_id"] in REGRESSION_IDS
    ]

    loaded_ids = {q["query_id"] for q in questions}

    if loaded_ids != REGRESSION_IDS:
        raise ValueError("Missing regression questions")

    print(f"Loaded {len(questions)} regression questions")

    if output_path.exists():

        with output_path.open(
            "r", encoding="utf-8"
        ) as file:
            results = json.load(file)

    else:
        results = []

    completed_ids = {
        record["query_id"]
        for record in results
    }

    for question in questions:

        query_id = question["query_id"]

        if query_id in completed_ids:
            print(f"Skipping completed query: {query_id}")
            continue

        print("\n" + "=" * 60)
        print(f"Evaluating {query_id}")
        print(question["query"])

        try:
            result = evaluate_question(agent, question)

        except GraphRecursionError:
            print(f"Recursion limit reached: {query_id}")

            result = {
                **question,
                "status": "recursion_limit_exceeded",
                "manual_evaluation": {
                    "task_success": False,
                    "failure_type": "recursion_limit",
                    "notes": "Agent exceeded the graph execution limit."
                }
            }

        results.append(result)

        temp_path = output_path.with_suffix(".tmp")

        with temp_path.open(
            "w", encoding="utf-8"
        ) as file:
            json.dump(
                results,
                file,
                indent=4,
                ensure_ascii=False
            )

        temp_path.replace(output_path)
        
        if result.get("status") == "recursion_limit_exceeded":
            continue

        trace = result["execution_trace"]

        print("\nTOOL CALLS:")

        for call in trace["tool_calls"]:
            print(call["name"], call["args"])

        print("\nFINAL ANSWER:")
        print(result["generated_answer"])

        print("\nTool coverage:")
        print(result["tool_coverage"])

        print("\nCitation validity:")
        print(result["citation_validity"])

        print(
            "LLM invocations:",
            trace["llm_invocations"]
        )

        print(
            "Latency:",
            round(result["latency_seconds"], 2),
            "seconds"
        )

    print(f"\nSaved {len(results)} agent evaluation results.")
    

def main():

    store = ExperimentStore(
            "data/experiments/experiments.json",
            "data/experiments/threshold_results.json"
        )

    analytics = ExperimentAnalytics(store)

    load_dotenv()

    input_path = Path("data/chunks.jsonl")
    with open(input_path, "r", encoding="utf-8") as file:
        chunks = [json.loads(line) for line in file if line.strip()]

    llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
        
    sparse = BM25Retriever(chunks)
    dense = DenseRetriever(chunks)
    retriever = HybridRetriever(sparse, dense)

    tools = create_tools(
        store,
        analytics,
        retriever
    )

    agent = build_agent(llm, tools)

    run_evaluation(agent)


if __name__ == "__main__":
    main()
    
