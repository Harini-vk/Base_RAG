"""Recompute retrieval metrics locally without calling the LLM."""
import argparse
import json
from pathlib import Path
from statistics import mean
from src.rag_pipeline import EVIDENCE_DISTANCE_THRESHOLD, DEFAULT_TOP_K
from src.vector_store import search_documents
from src.evaluation import retrieval_precision, retrieval_recall
from tests.evaluate_rag import load_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('file', type=Path)
    args = parser.parse_args()
    rows = json.loads(args.file.read_text(encoding='utf-8'))
    dataset = {r['id']: r for r in load_dataset()}
    if len(rows) != 50 or len(dataset) != 50 or {r['id'] for r in rows} != set(dataset):
        raise ValueError('Expected 50 unique results matching the dataset.')
    if DEFAULT_TOP_K != 3 or EVIDENCE_DISTANCE_THRESHOLD != 0.9:
        raise ValueError('Expected top_k=3 and threshold=0.9.')
    for row in rows:
        case = dataset[row['id']]
        for old, new in [('question','question'),('expected_sources','relevant_sources'),('expected_answer','expected_answer'),('expected_answerable','answerable'),('category','category')]:
            if row[old] != case[new]:
                raise ValueError(f'Dataset mismatch: {row["id"]}')
        if row['status'] not in ('success','insufficient_evidence') or row['evaluation_status'] not in ('success','not_applicable'):
            raise ValueError(f'Incomplete result: {row["id"]}')
        raw = search_documents(row['question'], top_k=DEFAULT_TOP_K)
        filtered = [c for c in raw if c['distance'] <= EVIDENCE_DISTANCE_THRESHOLD]
        sources = row['expected_sources']
        if list(dict.fromkeys(c['source'] for c in raw if c.get('source'))) != row['retrieved_sources']:
            raise ValueError(f'Retrieval changed for {row["id"]}; check index/config.')
        for prefix, chunks in [('raw',raw),('filtered',filtered)]:
            row[f'{prefix}_retrieval_precision'] = retrieval_precision(chunks,sources)
            row[f'{prefix}_retrieval_recall'] = retrieval_recall(chunks,sources)
        row['filtered_retrieved_sources'] = list(dict.fromkeys(c['source'] for c in filtered if c.get('source')))
        row['retrieval_metrics_provenance'] = 'local retrieval replay'
        print(row['id'], 'OK')
    output = args.file.with_name(args.file.stem + '_enriched.json')
    if output.exists():
        raise FileExistsError(output)
    temp = output.with_suffix('.json.tmp')
    temp.write_text(json.dumps(rows, indent=4, ensure_ascii=False), encoding='utf-8')
    temp.replace(output)
    for prefix in ('raw','filtered'):
        p = mean(r[f'{prefix}_retrieval_precision'] for r in rows if r[f'{prefix}_retrieval_precision'] is not None)
        r = mean(x[f'{prefix}_retrieval_recall'] for x in rows if x[f'{prefix}_retrieval_recall'] is not None)
        print(f'{prefix}: precision={p:.2%}, recall={r:.2%}, F1={2*p*r/(p+r) if p+r else 0:.2%}')
    print('Saved:', output)


if __name__ == '__main__':
    main()
