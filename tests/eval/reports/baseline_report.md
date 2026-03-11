# Retrieval Evaluation Report
*Generated: 2026-03-11T22:44:42*

## Summary
- **Questions evaluated**: 112
- **Total latency**: 1060885ms
- **Avg latency/query**: 9472ms

## Aggregate Metrics

| Metric | Value | Threshold | Status |
|--------|-------|-----------|--------|
| mean_hit@1 | 0.5804 | - | - |
| mean_hit@10 | 0.8393 | - | - |
| mean_hit@3 | 0.7679 | - | - |
| mean_hit@5 | 0.7946 | 0.8500 | **FAIL** |
| mean_ndcg@1 | 0.5804 | - | - |
| mean_ndcg@10 | 0.6907 | - | - |
| mean_ndcg@3 | 0.6880 | - | - |
| mean_ndcg@5 | 0.6906 | - | - |
| mean_precision@1 | 0.5804 | - | - |
| mean_precision@10 | 0.1420 | - | - |
| mean_precision@3 | 0.3571 | - | - |
| mean_precision@5 | 0.2446 | - | - |
| mean_recall@1 | 0.2217 | - | - |
| mean_recall@10 | 0.5104 | - | - |
| mean_recall@3 | 0.3914 | - | - |
| mean_recall@5 | 0.4449 | 0.6000 | **FAIL** |
| mean_rr | 0.6736 | 0.5000 | PASS |

## Per-Category Breakdown

| Category | MRR | Recall@5 | Hit@5 | Queries |
|----------|-----|----------|-------|---------|
| adversarial | 0.411 | 0.333 | 0.500 | 4 |
| comparison | 0.601 | 0.409 | 0.818 | 11 |
| factual | 0.786 | 0.562 | 0.907 | 43 |
| multi_chunk | 0.665 | 0.472 | 0.833 | 18 |
| negation | 0.944 | 0.426 | 1.000 | 9 |
| paraphrased | 0.508 | 0.262 | 0.571 | 14 |
| table | 0.449 | 0.295 | 0.538 | 13 |

## Per-Difficulty Breakdown

| Difficulty | MRR | Recall@5 | Hit@5 | Queries |
|------------|-----|----------|-------|---------|
| easy | 0.768 | 0.506 | 0.857 | 28 |
| medium | 0.705 | 0.463 | 0.828 | 58 |
| hard | 0.503 | 0.340 | 0.654 | 26 |

## Failures (23 queries with Hit@5 = 0)

- **je_factual_004** [factual/easy]: What was Jane's salary as a governess at Thornfield Hall?
  - Expected: {930, 932, 1005}
  - Retrieved: [1255, 1376, 1208, 1254, 1449]
- **je_factual_005** [factual/easy]: What is the name of Mr. Rochester's horse and his dog?
  - Expected: {1089, 1218, 1055}
  - Retrieved: [979, 1460, 1091, 975, 996]
- **je_factual_009** [factual/medium]: What happened to Thornfield Hall and how was Rochester injured?
  - Expected: {1169, 1452, 1372}
  - Retrieved: [1449, 1240, 1239, 1113, 1376]
- **je_multi_001** [multi_chunk/hard]: Trace Jane's journey from when she fled Thornfield to when she was taken in by the Rivers family.
  - Expected: {1290, 1443, 1325}
  - Retrieved: [1319, 1444, 1470, 1376, 1180]
- **je_comparison_002** [comparison/medium]: Compare the fates of Eliza and Georgiana Reed after their mother's death.
  - Expected: {1166, 1167}
  - Retrieved: [1155, 1164, 812, 1137, 1153]
- **je_comparison_003** [comparison/medium]: How do Miss Temple and Mr. Brocklehurst differ in their treatment of the students at Lowood?
  - Expected: {867, 894, 871}
  - Retrieved: [892, 887, 891, 843, 844]
- **je_paraphrase_001** [paraphrased/easy]: What was the famous speech Jane gave to Rochester about being his equal despite her social standing?
  - Expected: {1185, 1314, 1183}
  - Retrieved: [1184, 1190, 1230, 1476, 1466]
- **je_paraphrase_004** [paraphrased/medium]: How did Rochester describe his connection to Jane using the metaphor of a string?
  - Expected: {1181}
  - Retrieved: [1472, 1190, 1230, 1197, 1284]
- **je_paraphrase_005** [paraphrased/hard]: What was Rochester's story about the French opera dancer he was involved with before Jane?
  - Expected: {1021, 1022, 1015}
  - Retrieved: [1024, 1472, 1184, 1190, 1450]
- **je_table_004** [table/hard]: What were the key locations and their distances mentioned in the novel relative to Thornfield Hall?
  - Expected: {1089, 939, 931}
  - Retrieved: [1443, 981, 1226, 950, 960]

## Regression Gate

- mean_hit@5 >= 0.85: 0.7946 [FAIL]
- mean_recall@5 >= 0.6: 0.4449 [FAIL]
- mean_rr >= 0.5: 0.6736 [PASS]

**Overall: FAIL**