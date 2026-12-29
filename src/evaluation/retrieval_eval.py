import json
from pathlib import Path
from statistics import mean
from time import perf_counter

KS = (1, 3, 5)
DATA = Path('data')
EVAL = DATA / 'evaluation'


def score_at_k(ranked_ids, relevant_ids, k):
    relevant = set(relevant_ids)
    if not relevant:
        raise ValueError('Relevance labels required')
    top = ranked_ids[:k]
    hits = set(top) & relevant
    return {
        'hit': int(bool(hits)),
        'recall': len(hits) / len(relevant),
        'rr': next((1 / rank for rank, cid in enumerate(top, 1)
                    if cid in relevant), 0.0),
    }


def evaluate(retrievers, questions):
    rows = []
    for q in questions:
        if not q['answerable']:
            continue
        for name, retriever in retrievers.items():
            start = perf_counter()
            results = retriever.retrieve(q['query'], top_k=max(KS))
            elapsed = perf_counter() - start
            ids = [r['chunk_id'] for r in results]
            rows.append({
                'query_id': q['query_id'], 'query': q['query'],
                'category': q['category'],
                'development_query': q['development_query'],
                'retriever': name, 'retrieved_chunk_ids': ids,
                'relevant_chunk_ids': q['relevant_chunk_ids'],
                'latency_ms': elapsed * 1000,
                'metrics': {str(k): score_at_k(ids, q['relevant_chunk_ids'], k)
                            for k in KS},
            })
    return rows


def summarize(rows):
    summary = {}
    for name in sorted({r['retriever'] for r in rows}):
        selected = [r for r in rows if r['retriever'] == name]
        summary[name] = {}
        for subset, group in [('all', selected),
                              ('development', [r for r in selected if r['development_query']]),
                              ('new', [r for r in selected if not r['development_query']])]:
            if not group:
                continue
            metrics = {'query_count': len(group),
                       'mean_latency_ms': mean(r['latency_ms'] for r in group)}
            for k in KS:
                for key, label in [('hit', 'hit_rate'), ('recall', 'recall'), ('rr', 'mrr')]:
                    metrics[f'{label}@{k}'] = mean(r['metrics'][str(k)][key] for r in group)
            summary[name][subset] = metrics
    return summary


def main():
    from src.retrieval.sparse import BM25Retriever
    from src.retrieval.dense import DenseRetriever
    from src.retrieval.hybrid import HybridRetriever
    with (DATA / 'chunks.jsonl').open(encoding='utf-8') as f:
        chunks = [json.loads(line) for line in f if line.strip()]
    questions = json.loads((EVAL / 'retrieval_eval.json').read_text(encoding='utf-8'))
    known = {c['chunk_id'] for c in chunks}
    missing = {cid for q in questions for cid in q['relevant_chunk_ids']} - known
    if missing:
        raise ValueError(f'Unknown annotated chunk IDs: {sorted(missing)}')
    sparse = BM25Retriever(chunks)
    dense = DenseRetriever(chunks)
    hybrid = HybridRetriever(sparse, dense, rrf_k=60)
    retrievers = {'bm25': sparse, 'dense': dense, 'hybrid': hybrid}
    # Warm up query paths; exclude startup and warm-up from measured latency.
    for r in retrievers.values():
        r.retrieve('classification metrics', top_k=5)
    rows = evaluate(retrievers, questions)
    summary = summarize(rows)
    for filename, data in [('retrieval_results.json', rows), ('retrieval_summary.json', summary)]:
        (EVAL / filename).write_text(json.dumps(data, indent=2), encoding='utf8')
    for name, subsets in summary.items():
        for subset, m in subsets.items():
            print(f'{name:8} {subset:12} n={m["query_count"]:2} '
                  f'Hit@5={m["hit_rate@5"]:.3f} Recall@5={m["recall@5"]:.3f} '
                  f'MRR@5={m["mrr@5"]:.3f} latency={m["mean_latency_ms"]:.2f} ms')


if __name__ == '__main__':
    main()
