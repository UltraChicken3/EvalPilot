from src.retrieval.sparse import BM25Retriever
from src.retrieval.dense import DenseRetriever
from pathlib import Path
import json

class HybridRetriever:
    
    def __init__(self, sparse_retriever, dense_retriever, rrf_k: int=60):
        
        if rrf_k <= 0:
            raise ValueError("rrf_k must be positive")
        self.sparse_retriever = sparse_retriever
        self.dense_retriever = dense_retriever
        self.rrf_k = rrf_k
    
    def retrieve(self, query: str, top_k: int=5, candidate_k: int=10) -> list[dict]:
        
        if top_k <= 0:
            raise ValueError("top_k must be a positive integer")
        if candidate_k <= 0:
            raise ValueError("candidate_k must be a positive integer")
        if not query.strip():
            return []
        if candidate_k < top_k:
            raise ValueError("candidate_k must be at least top_k")
        
        
        sparse_results = self.sparse_retriever.retrieve(query, candidate_k)
        
        dense_results = self.dense_retriever.retrieve(query, candidate_k)
        
        fused = {}
        
        for result in sparse_results:
            chunk_id = result["chunk_id"]
            rrf = 1 / (self.rrf_k + result["rank"])
            fused[chunk_id] = {
                **result,
                "bm25_score" : result["score"],
                "bm25_rank" : result["rank"],
                "dense_score" : None,
                "dense_rank" : None,
                "score" : rrf
            }
        
        for result in dense_results:
            chunk_id = result["chunk_id"]
            rrf = 1 / (self.rrf_k + result["rank"])
            
            if chunk_id in fused:
                fused[chunk_id]["score"] += rrf
                fused[chunk_id]["dense_score"] = result["score"]
                fused[chunk_id]["dense_rank"] = result["rank"]
            else:
                fused[chunk_id] = {
                    **result,
                    "bm25_score" : None,
                    "bm25_rank" : None,
                    "dense_score" : result["score"],
                    "dense_rank" : result["rank"],
                    "score" : rrf
                }
            
        ranked = sorted(fused.values(), key=lambda x: x["score"], reverse=True)
        ranked = ranked[:top_k]
        
        for rank, result in enumerate(ranked, start=1):
            result["rank"] = rank
        return ranked
            
        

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
        "How reliable are the positive predictions?",
        "How many actual positive cases were identified?",
        "What happens if my classifier never predicts a positive sample?",
        "quantum entanglement",
        ""
    ]
        
    sparse = BM25Retriever(chunks)
    dense = DenseRetriever(chunks)
    hybrid = HybridRetriever(sparse, dense, rrf_k=60)
    
    for query in queries:
        results = hybrid.retrieve(query, top_k=5, candidate_k=10)
        for result in results:
            print(f"Chunk ID: {result['chunk_id']}")
            print(f"Hybrid rank: {result['rank']}")
            print(f"RRF score: {result['score']:.6f}")
            print(f"BM25 rank: {result['bm25_rank']}")
            print(f"Dense rank: {result['dense_rank']}")
            print(f"Text: {result['text'][:300]}")
            print("-" * 50)



if __name__ == "__main__":
    main()