from typing import Literal
from langchain_core.tools import tool
from pathlib import Path
import json

from src.experiments.store import ExperimentStore
from src.experiments.analytics import ExperimentAnalytics
from src.retrieval.sparse import BM25Retriever
from src.retrieval.dense import DenseRetriever
from src.retrieval.hybrid import HybridRetriever


Metric = Literal[
    "precision",
    "recall",
    "f1",
    "accuracy",
    "roc_auc",
    "average_precision"
]

ThresholdMetric = Literal[
    "precision",
    "recall",
    "f1",
    "accuracy"
]

Split = Literal["validation", "test"]


def create_tools(
    store: ExperimentStore,
    analytics: ExperimentAnalytics,
    retriever: HybridRetriever
):

    @tool
    def list_experiments(
        split: Split | None = None
    ) -> list[dict]:
        """List available ML experiments and their identifiers.
        Optionally filter by validation or test split.
        Use this to discover available experiments.
        """
        return store.list_experiments(split)

    @tool
    def get_experiment(experiment_id: str) -> dict:
        """Retrieve the configuration, metrics, threshold,
        confusion matrix and provenance of an experiment.
        """
        return store.get_experiment(experiment_id)

    @tool
    def compare_experiments(
        experiment_a: str,
        experiment_b: str
    ) -> dict:
        """Compare two compatible experiments.

        Metric differences are calculated as B minus A.
        Experiments must use the same dataset, evaluation
        split and positive label.
        """
        return analytics.compare_experiments(
            experiment_a, experiment_b
        )

    @tool
    def rank_experiments(
        metric: Metric,
        split: Split = "validation",
        top_k: int = 5
    ) -> list[dict]:
        """Rank experiments by a specified evaluation metric.
        Returns the highest-performing experiments first.
        """
        return analytics.rank_experiments(
            metric, split, top_k
        )

    @tool
    def analyze_thresholds(experiment_id: str) -> dict:
        """Analyze previously evaluated classification thresholds.

        Returns threshold results and the thresholds
        maximizing precision, recall and F1.
        """
        return analytics.analyze_thresholds(experiment_id)

    @tool
    def find_threshold(
        experiment_id: str,
        min_precision: float = 0.0,
        min_recall: float = 0.0,
        optimize_metric: ThresholdMetric = "f1"
    ) -> dict:
        """Find the best previously evaluated threshold
        satisfying minimum precision and recall constraints.

        Constraints must be between 0 and 1.
        Does not evaluate new or unseen thresholds.
        """
        return analytics.find_threshold(
            experiment_id,
            min_precision,
            min_recall,
            optimize_metric
        )

    @tool
    def retrieve_knowledge(
        query: str,
        top_k: int = 5
    ) -> list[dict]:
        """Retrieve technical documentation about machine
        learning classification metrics, evaluation methods
        and classification threshold tuning.

        Use this for theoretical explanations and supporting
        evidence when interpreting experimental results.
        """
        if not 1 <= top_k <= 10:
            raise ValueError("top_k must be between 1 and 10")

        results = retriever.retrieve(
            query,
            top_k=top_k,
            candidate_k=10
        )

        return [
            {
                "chunk_id": chunk["chunk_id"],
                "title": chunk["title"],
                "source_url": chunk["source_url"],
                "headings": chunk["headings"],
                "text": chunk["text"]
            }
            for chunk in results
        ]

    return [
        list_experiments,
        get_experiment,
        compare_experiments,
        rank_experiments,
        analyze_thresholds,
        find_threshold,
        retrieve_knowledge
    ]
    
  
  
def main():  
    store = ExperimentStore(
            "data/experiments/experiments.json",
            "data/experiments/threshold_results.json"
        )

    analytics = ExperimentAnalytics(store)

    input_path = Path("data/chunks.jsonl")
    with open(input_path, "r", encoding="utf-8") as file:
        chunks = [json.loads(line) for line in file if line.strip()]
        
    sparse = BM25Retriever(chunks)
    dense = DenseRetriever(chunks)
    retriever = HybridRetriever(sparse, dense)

    tools = create_tools(store, analytics, retriever)

    for t in tools:
        print(t.name)
        print(t.args)
        print("-" * 50)
    tool_map = {t.name: t for t in tools}

    print(
        tool_map["rank_experiments"].invoke({
            "metric": "recall",
            "top_k": 1
        })
    )

    print(
        tool_map["find_threshold"].invoke({
            "experiment_id": "xgb_weight_100",
            "min_precision": 0.8,
            "optimize_metric": "recall"
        })
    )

    print(
        tool_map["retrieve_knowledge"].invoke({
            "query": "What is weighted precision?",
            "top_k": 3
        })
    )
    
    

if __name__ == "__main__":
    main()