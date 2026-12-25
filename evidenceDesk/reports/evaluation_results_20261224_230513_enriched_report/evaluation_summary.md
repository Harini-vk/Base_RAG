# EvidenceDesk Evaluation Report

Source: evaluation_results_20261224_230513_enriched.json

- Questions evaluated: 50
- Expected questions: 50
- Complete evaluation: True
- Pipeline errors: 0
- Evaluation errors: 0

## Overall performance

| Metric | Score | Samples |
|---|---:|---:|
| Raw retrieval precision | 58.57% | 35 |
| Raw retrieval recall | 100.00% | 35 |
| Raw F1 (from mean P/R) | 73.87% | 35 |
| Filtered retrieval precision | 58.57% | 35 |
| Filtered retrieval recall | 100.00% | 35 |
| Filtered F1 (from mean P/R) | 73.87% | 35 |
| Evidence accuracy | 100.00% | 50 |
| Citation validity | 100.00% | 35 |
| Answer correctness | 100.00% | 35 |
| Faithfulness | 100.00% | 35 |
| Abstention accuracy | 100.00% | 15 |
| Answerable acceptance rate | 100.00% | 35 |

## Latency

- Mean: 12.20 seconds
- Median: 14.70 seconds
- Maximum: 25.07 seconds

## Status counts

- insufficient_evidence: 15
- success: 35

## Unsupported-query filtering

- Empty after filtering: 4/15 (26.67%)

## Metric interpretation

- Retrieval metrics are document-level averages; F1 is the harmonic mean of aggregate precision and recall.
- Missing scores are excluded, not treated as zero.
- Answer correctness and faithfulness are LLM-judged.
- Retrieval provenance: local retrieval replay.

## Retrieval optimization comparison

Historical experiment values supplied for the same expanded 50-question development dataset; baseline values are not recomputed by this script.

| Setting / metric | Before | Optimized |
|---|---:|---:|
| Chunk size (words) | 80 | 40 |
| Overlap (words) | 15 | 15 |
| Top K | 3 | 3 |
| Distance threshold | 1.50 | 0.90 |
| Indexed chunks | 32 | 60 |
| Precision | 43.81% | 58.57% |
| Recall | 100% | 100% |
| F1 | 60.93% | 73.87% |

Precision improved by 14.76 percentage points (approximately 33.7% relative).

The synthetic development dataset was also used for configuration selection. These results are not an independent held-out benchmark or production accuracy guarantee.
