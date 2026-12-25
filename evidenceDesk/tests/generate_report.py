"""Generate an offline Markdown evaluation report from EvidenceDesk JSON results."""
import argparse
import json
from pathlib import Path
from statistics import mean, median
from collections import Counter


def generate(path, expected_count=None, comparison=False):
    rows = json.loads(path.read_text(encoding='utf-8-sig'))
    if not isinstance(rows, list) or not rows or len({r['id'] for r in rows}) != len(rows):
        raise ValueError('Expected a nonempty list of unique question IDs')
    errors = sum(r['status'] == 'error' for r in rows)
    judge_errors = sum(r['evaluation_status'] == 'error' for r in rows)
    complete = expected_count is not None and len(rows) == expected_count and not errors and not judge_errors
    lines = ['# EvidenceDesk Evaluation Report', '', f'Source: {path.name}', '', f'- Questions evaluated: {len(rows)}', f'- Expected questions: {expected_count if expected_count is not None else "Not specified"}', f'- Complete evaluation: {complete if expected_count is not None else "Not verified"}', f'- Pipeline errors: {errors}', f'- Evaluation errors: {judge_errors}', '', '## Overall performance', '', '| Metric | Score | Samples |', '|---|---:|---:|']
    def metric(label, values):
        values = [v for v in values if v is not None]
        lines.append(f'| {label} | {mean(values):.2%} | {len(values)} |' if values else f'| {label} | N/A | 0 |')
    for prefix, label in [('raw_', 'Raw'), ('filtered_', 'Filtered')]:
        pairs = [(r.get(prefix+'retrieval_precision'), r.get(prefix+'retrieval_recall')) for r in rows]
        pairs = [(p,q) for p,q in pairs if p is not None and q is not None]
        metric(label+' retrieval precision', [p for p,q in pairs]); metric(label+' retrieval recall', [q for p,q in pairs])
        if pairs:
            p,q = mean(p for p,q in pairs), mean(q for p,q in pairs)
            metric(label+' F1 (from mean P/R)', [2*p*q/(p+q) if p+q else 0]*len(pairs))
    for key,label in [('evidence_correct','Evidence accuracy'),('citation_valid','Citation validity'),('correctness','Answer correctness'),('faithfulness','Faithfulness'),('abstention_correct','Abstention accuracy')]:
        metric(label,[r.get(key) for r in rows])
    metric('Answerable acceptance rate',[r['status']=='success' for r in rows if r['expected_answerable']])
    latency=[r['latency_seconds'] for r in rows if r.get('latency_seconds') is not None]
    lines += ['', '## Latency', '', f'- Mean: {mean(latency):.2f} seconds', f'- Median: {median(latency):.2f} seconds', f'- Maximum: {max(latency):.2f} seconds'] if latency else []
    lines += ['', '## Status counts', ''] + [f'- {k}: {v}' for k,v in sorted(Counter(r['status'] for r in rows).items())]
    unsupported=[r for r in rows if not r['expected_answerable'] and 'filtered_retrieved_sources' in r]
    if unsupported:
        empty=sum(not r['filtered_retrieved_sources'] for r in unsupported)
        lines += ['', '## Unsupported-query filtering', '', f'- Empty after filtering: {empty}/{len(unsupported)} ({empty/len(unsupported):.2%})']
    lines += ['', '## Metric interpretation', '', '- Retrieval metrics are document-level averages; F1 is the harmonic mean of aggregate precision and recall.', '- Missing scores are excluded, not treated as zero.', '- Answer correctness and faithfulness are LLM-judged.', '- Retrieval provenance: '+', '.join(sorted({r.get('retrieval_metrics_provenance','not recorded') for r in rows}))+'.']
    if comparison:
        lines += ['', '## Retrieval optimization comparison', '', 'Historical experiment values supplied for the same expanded 50-question development dataset; baseline values are not recomputed by this script.', '', '| Setting / metric | Before | Optimized |', '|---|---:|---:|', '| Chunk size (words) | 80 | 40 |', '| Overlap (words) | 15 | 15 |', '| Top K | 3 | 3 |', '| Distance threshold | 1.50 | 0.90 |', '| Indexed chunks | 32 | 60 |', '| Precision | 43.81% | 58.57% |', '| Recall | 100% | 100% |', '| F1 | 60.93% | 73.87% |', '', 'Precision improved by 14.76 percentage points (approximately 33.7% relative).', '', 'The synthetic development dataset was also used for configuration selection. These results are not an independent held-out benchmark or production accuracy guarantee.']
    out=path.parent/(path.stem+'_report'); out.mkdir(exist_ok=True)
    dest=out/'evaluation_summary.md'; dest.write_text('\n'.join(lines)+'\n',encoding='utf-8'); return dest

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results',type=Path)
    parser.add_argument('--expected-count',type=int)
    parser.add_argument('--phase3-comparison',action='store_true',help='Include historical EvidenceDesk phase 3 experiment comparison')
    args=parser.parse_args()
    print('Saved:',generate(args.results,args.expected_count,args.phase3_comparison))
