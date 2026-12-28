from rank_bm25 import BM25Okapi
import re
from pathlib import Path
import json
import numpy as np

def tokenize(text: str) -> list[str]:
    tokens = re.findall(r"\b\w+\b", text.lower())
    return tokens

class BM25Retriever:
    
    def __init__(self, chunks: list[dict]):
        self.chunks = chunks
        self.tokens = [tokenize(chunk["search_text"]) for chunk in chunks]
        self.bm25 = BM25Okapi(self.tokens)
        
    
    def retrieve(self, query: str, top_k: int=5) -> list[dict]:
        
        tokenized_query = tokenize(query)
        if not tokenized_query:
            return []
        
        scores = self.bm25.get_scores(tokenized_query)
        query_terms = set(tokenized_query)
        indices = np.argsort(-scores, kind="stable")
        indices = [idx for idx in indices
                   if query_terms.intersection(self.tokens[idx])]
        
        if top_k > 0:
            top = indices[:top_k]
        else:
            raise ValueError("top_k has to be a positive integer")
        
        results = []
        
        for rank, idx in enumerate(top, start=1):
            result = {
                **self.chunks[idx],
                "score" : float(scores[idx]),
                "rank" : rank
            }
            results.append(result)
        return results
                    

def main():
    input_path = Path("data/chunks.jsonl")
    with open(input_path, "r", encoding="utf-8") as file:
        chunks = [json.loads(line) for line in file if line.strip()]

    queries = [
        "precision_score",
        "zero_division",
        "UndefinedMetricWarning",
        "What is weighted precision?",
        "How does lowering the classification threshold affect recall?",
        "TunedThresholdClassifierCV cross-validation",
        "quantum entanglement",
        ""
    ]

    retriever = BM25Retriever(chunks)
    for query in queries:
        print(f"\nQuery: {query!r}")
        print("="*50)
        results = retriever.retrieve(query, 5)
        if not results:
            print("No matching Chunks found")
        for result in results:
            print(f"Chunk ID: {result["chunk_id"]}\n Score: {result["score"]:.4f}\n Search Text: {result["search_text"][:300]}\n\n")


    '''
    print(tokenize(chunks[0]["search_text"]))

    examples = [
        "**precision_score**: Calculates precision.",
        "average='macro'",
        "sklearn.metrics.precision_score",
        "precision-recall curve",
        "What does zero_division do?",
        "TP / (TP + FP)",
        "TunedThresholdClassifierCV"
    ]

    for example in examples:
        print(tokenize(example))
    '''
    

if __name__ == "__main__":
    main()