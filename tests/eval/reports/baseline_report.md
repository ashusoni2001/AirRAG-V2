# Retrieval Evaluation Report
*Generated: 2026-03-12T17:44:47*

## Summary
- **Questions evaluated**: 112
- **Total latency**: 138426ms
- **Avg latency/query**: 1236ms

## Aggregate Metrics

| Metric | Value | Threshold | Status |
|--------|-------|-----------|--------|
| mean_hit@1 | 0.5446 | - | - |
| mean_hit@10 | 0.8393 | - | - |
| mean_hit@3 | 0.7500 | - | - |
| mean_hit@5 | 0.7946 | 0.8500 | **FAIL** |
| mean_ndcg@1 | 0.5446 | - | - |
| mean_ndcg@10 | 0.6686 | - | - |
| mean_ndcg@3 | 0.6629 | - | - |
| mean_ndcg@5 | 0.6698 | - | - |
| mean_precision@1 | 0.5446 | - | - |
| mean_precision@10 | 0.1518 | - | - |
| mean_precision@3 | 0.3452 | - | - |
| mean_precision@5 | 0.2571 | - | - |
| mean_recall@1 | 0.2202 | - | - |
| mean_recall@10 | 0.5774 | - | - |
| mean_recall@3 | 0.4048 | - | - |
| mean_recall@5 | 0.5000 | 0.6000 | **FAIL** |
| mean_rr | 0.6517 | 0.5000 | PASS |

## Per-Category Breakdown

| Category | MRR | Recall@5 | Hit@5 | Queries |
|----------|-----|----------|-------|---------|
| adversarial | 0.469 | 0.667 | 0.750 | 4 |
| comparison | 0.606 | 0.515 | 0.909 | 11 |
| factual | 0.737 | 0.562 | 0.860 | 43 |
| multi_chunk | 0.650 | 0.463 | 0.722 | 18 |
| negation | 0.796 | 0.481 | 1.000 | 9 |
| paraphrased | 0.596 | 0.369 | 0.643 | 14 |
| table | 0.426 | 0.436 | 0.615 | 13 |

## Per-Difficulty Breakdown

| Difficulty | MRR | Recall@5 | Hit@5 | Queries |
|------------|-----|----------|-------|---------|
| easy | 0.783 | 0.560 | 0.929 | 28 |
| medium | 0.694 | 0.529 | 0.828 | 58 |
| hard | 0.417 | 0.372 | 0.577 | 26 |

## Failures (23 queries with Hit@5 = 0)

- **je_factual_004** [factual/easy]: What was Jane's salary as a governess at Thornfield Hall?
  - Expected: {930, 932, 1005}
  - Retrieved: [794, 1255, 1376, 1254, 1208]
- **je_factual_005** [factual/easy]: What is the name of Mr. Rochester's horse and his dog?
  - Expected: {1089, 1218, 1055}
  - Retrieved: [979, 1460, 984, 1091, 975]
- **je_factual_009** [factual/medium]: What happened to Thornfield Hall and how was Rochester injured?
  - Expected: {1450, 1452, 1454}
  - Retrieved: [1449, 1240, 1239, 1113, 1376]
- **je_multi_001** [multi_chunk/hard]: Trace Jane's journey from when she fled Thornfield to when she was taken in by the Rivers family.
  - Expected: {1289, 1290}
  - Retrieved: [1319, 1470, 1376, 1444, 1180]
- **je_multi_003** [multi_chunk/hard]: Describe the sequence of events that led to the interruption of Jane and Rochester's wedding.
  - Expected: {1237, 1238, 1239}
  - Retrieved: [794, 1246, 1184, 1214, 1376]
- **je_comparison_001** [comparison/hard]: Compare how Rochester and St. John Rivers each proposed to Jane and her responses.
  - Expected: {1412}
  - Retrieved: [1472, 1483, 1463, 1474, 1471]
- **je_paraphrase_004** [paraphrased/medium]: How did Rochester describe his connection to Jane using the metaphor of a string?
  - Expected: {1181}
  - Retrieved: [1472, 1190, 1185, 1230, 1197]
- **je_paraphrase_005** [paraphrased/hard]: What was Rochester's story about the French opera dancer he was involved with before Jane?
  - Expected: {1019, 1021, 1022}
  - Retrieved: [1024, 1472, 1231, 1184, 1065]
- **je_table_004** [table/hard]: What were the key locations and their distances mentioned in the novel relative to Thornfield Hall?
  - Expected: {1089}
  - Retrieved: [1443, 981, 1226, 950, 1449]
- **je_table_005** [table/hard]: What were the different monetary amounts mentioned throughout Jane's story?
  - Expected: {1289, 1286}
  - Retrieved: [1138, 1341, 1264, 1135, 930]

## Regression Gate

- mean_hit@5 >= 0.85: 0.7946 [FAIL]
- mean_recall@5 >= 0.6: 0.5000 [FAIL]
- mean_rr >= 0.5: 0.6517 [PASS]

**Overall: FAIL**