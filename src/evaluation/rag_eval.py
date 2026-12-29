from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
import json
from pathlib import Path
from time import perf_counter
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.sparse import BM25Retriever
from src.retrieval.dense import DenseRetriever
from src.rag.pipeline import RAGPipeline


EVAL_DIR = Path("data/evaluation")

SELECTED_IDS = {
    "RET-002",
    "RET-006",
    "RET-008",
    "RET-011",
    "RET-013",
    "RET-015",
    "RET-017",
    "RET-020",
    "RET-021",
    "RET-023"
}

def load_eval_questions() -> list[dict]:

    path = EVAL_DIR / "retrieval_eval.json"

    with path.open("r", encoding="utf-8") as file:
        records = json.load(file)

    return [
        record for record in records
        if record["query_id"] in SELECTED_IDS
    ]
    
def evaluate_question(
    pipeline: RAGPipeline,
    record: dict
) -> dict:

    start = perf_counter()

    response = pipeline.answer(record["query"])

    elapsed = perf_counter() - start

    validation = response["citation_validation"]

    cited_ids = validation["cited_source_ids"]
    valid_ids = validation["valid_source_ids"]

    citation_validity = (
        len(valid_ids) / len(cited_ids)
        if cited_ids else None
    )

    retrieved_ids = {
        source["chunk_id"]
        for source in response["sources"]
    }

    relevant_ids = set(record["relevant_chunk_ids"])

    retrieval_hit = (
        bool(retrieved_ids & relevant_ids)
        if record["answerable"] else None
    )

    return {
        **record,

        "generated_answer": response["answer"],
        "retrieved_sources": response["sources"],

        "retrieval_hit": retrieval_hit,

        "citation_validation": validation,
        "citation_validity": citation_validity,
        "citation_present": bool(cited_ids),

        "latency": {
            **response.get("latency", {}),
            "total_seconds": elapsed
        },

        "manual_evaluation": {
            "correctness": None,
            "groundedness": None,
            "appropriate_abstention": None,
            "failure_type": None,
            "notes": None
        }
    }
    
def run_evaluation(pipeline: RAGPipeline):

    questions = load_eval_questions()
    
    loaded_ids = {
        question["query_id"]
        for question in questions
    }

    missing_ids = SELECTED_IDS - loaded_ids

    if missing_ids:
        raise ValueError(
            f"Missing evaluation questions: {missing_ids}"
        )

    print(f"Loaded {len(questions)} evaluation questions")

    output_path = EVAL_DIR / "rag_results.json"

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

        print(f"\nEvaluating {query_id}")
        print(question["query"])

        result = evaluate_question(
            pipeline,
            question
        )

        results.append(result)

        temp_path = output_path.with_suffix(".tmp")

        with temp_path.open("w", encoding="utf-8") as file:
            json.dump(
                results,
                file,
                indent=4,
                ensure_ascii=False
            )

        temp_path.replace(output_path)

        print(result["generated_answer"])

        print(
            "Citation validity:",
            result["citation_validity"]
        )

        print(
            "Latency:",
            round(result["latency"]["total_seconds"], 2),
            "seconds"
        )

    print(f"\nSaved {len(results)} evaluation results.")


def main():

    load_dotenv()
    input_path = Path("data/chunks.jsonl")
    with open(input_path, "r", encoding="utf-8") as file:
        chunks = [json.loads(line) for line in file if line.strip()]
    
    llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
        
    sparse = BM25Retriever(chunks)
    dense = DenseRetriever(chunks)
    retriever = HybridRetriever(sparse, dense)

    pipeline = RAGPipeline(retriever, llm)

    run_evaluation(pipeline)


if __name__ == "__main__":
    main()