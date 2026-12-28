from sentence_transformers import SentenceTransformer
import faiss
from pathlib import Path
import json

class DenseRetriever:
    
    def __init__(self, chunks: list[dict]):
        
        if not chunks:
            raise ValueError("Cannot initialize model with empty corpus")
        
        self.chunks = chunks
        self.model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        texts = [chunk["search_text"] for chunk in chunks]
        self.embeddings = self.model.encode(texts, batch_size=32, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=True)
        self.index = faiss.IndexFlatIP(self.embeddings.shape[1])
        self.index.add(self.embeddings)
    
    
    def retrieve(self, query: str, top_k: int=5) -> list[dict]:
        
        if top_k <= 0:
            raise ValueError("top_k has to be a positive integer")
        if not query or query.strip() == "":
            return []
        if top_k > self.index.ntotal:
            top_k = self.index.ntotal
            print("top_k cannot exceed total number of vectors and has been reduced to: ", top_k)
        
        query_embedding = self.model.encode([query], normalize_embeddings=True, convert_to_numpy=True)
        
        scores, indices = self.index.search(query_embedding, k=top_k)
        
        results = []
        
        for rank, (score, idx) in enumerate(zip(scores[0], indices[0]), start=1):
            if idx == -1:
                continue
            result = {
                **self.chunks[idx],
                "score" : float(score),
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
        "How reliable are the positive predictions?",
        "How many actual positive cases were identified?",
        "What happens if my classifier never predicts a positive sample?",
        "quantum entanglement",
        ""
    ]
    
    retriever = DenseRetriever(chunks)
    for query in queries:
        print(f"\nQuery: {query!r}")
        print("="*50)
        results = retriever.retrieve(query, 5)
        if not results:
            print("No matching Chunks found")
        for result in results:
            print(f"Chunk ID: {result["chunk_id"]}\n Score: {result["score"]:.4f}\n Search Text: {result["search_text"][:300]}\n\n")
    
    
    
if __name__ == "__main__":
    main()