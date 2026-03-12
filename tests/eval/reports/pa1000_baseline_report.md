# Retrieval Evaluation Report
*Generated: 2026-03-12T19:46:27*

## Summary
- **Questions evaluated**: 36
- **Total latency**: 23596ms
- **Avg latency/query**: 655ms

## Aggregate Metrics

| Metric | Value | Threshold | Status |
|--------|-------|-----------|--------|
| mean_hit@1 | 0.5833 | - | - |
| mean_hit@10 | 0.9167 | - | - |
| mean_hit@3 | 0.7778 | - | - |
| mean_hit@5 | 0.8056 | 0.8500 | **FAIL** |
| mean_ndcg@1 | 0.5833 | - | - |
| mean_ndcg@10 | 0.7083 | - | - |
| mean_ndcg@3 | 0.7005 | - | - |
| mean_ndcg@5 | 0.6930 | - | - |
| mean_precision@1 | 0.5833 | - | - |
| mean_precision@10 | 0.1778 | - | - |
| mean_precision@3 | 0.3889 | - | - |
| mean_precision@5 | 0.2778 | - | - |
| mean_recall@1 | 0.2083 | - | - |
| mean_recall@10 | 0.6852 | - | - |
| mean_recall@3 | 0.4491 | - | - |
| mean_recall@5 | 0.5324 | 0.6000 | **FAIL** |
| mean_rr | 0.6934 | 0.5000 | PASS |

## Per-Category Breakdown

| Category | MRR | Recall@5 | Hit@5 | Queries |
|----------|-----|----------|-------|---------|
| adversarial | 0.833 | 0.722 | 1.000 | 3 |
| comparison | 0.708 | 0.375 | 1.000 | 4 |
| factual | 0.736 | 0.639 | 0.833 | 12 |
| multi_chunk | 0.852 | 0.667 | 0.833 | 6 |
| negation | 0.778 | 0.556 | 1.000 | 3 |
| paraphrased | 0.275 | 0.083 | 0.250 | 4 |
| table | 0.562 | 0.458 | 0.750 | 4 |

## Per-Difficulty Breakdown

| Difficulty | MRR | Recall@5 | Hit@5 | Queries |
|------------|-----|----------|-------|---------|
| easy | 0.796 | 0.593 | 0.889 | 9 |
| medium | 0.677 | 0.556 | 0.833 | 18 |
| hard | 0.623 | 0.426 | 0.667 | 9 |

## Failures (7 queries with Hit@5 = 0)

- **pa_factual_010** [factual/easy]: How do you adjust the display brightness on the Pa1000?
  - Expected: {2638}
  - Retrieved: [3064, 2760, 1535, 2230, 3061]
- **pa_factual_012** [factual/medium]: What are the two USB ports available on the KORG Pa1000 for MIDI communication?
  - Expected: {2688, 2690, 2696}
  - Retrieved: [2692, 2687, 3064, 1516, 2694]
- **pa_multi_002** [multi_chunk/hard]: Explain the full process of creating a new SongBook Entry on the Pa1000, including choosing styles, sounds, and saving.
  - Expected: {1680, 1681, 1674}
  - Retrieved: [1761, 1762, 1679, 1510, 1678]
- **pa_table_001** [table/hard]: What are the available LFO waveforms in the Pa1000's Sound editor?
  - Expected: {2073, 2074}
  - Retrieved: [2478, 2581, 2335, 2341, 2587]
- **pa_paraphrased_001** [paraphrased/medium]: How can I make a real-sounding copy of my singing voice on the Pa1000?
  - Expected: {2209, 2211, 2212}
  - Retrieved: [2760, 1510, 1722, 3061, 3060]
- **pa_paraphrased_002** [paraphrased/medium]: How do I organize my concert song list on the Pa1000 so I can quickly switch between songs during a live show?
  - Expected: {1668, 1669, 1671}
  - Retrieved: [1512, 3063, 3062, 2596, 1602]
- **pa_paraphrased_004** [paraphrased/hard]: How do I make the Pa1000's sounds respond to how hard I press the keys?
  - Expected: {2072, 2068, 2071}
  - Retrieved: [2760, 3060, 2001, 2096, 1722]

## Regression Gate

- mean_hit@5 >= 0.85: 0.8056 [FAIL]
- mean_recall@5 >= 0.6: 0.5324 [FAIL]
- mean_rr >= 0.5: 0.6934 [PASS]

**Overall: FAIL**