# Eval Report Comparison

## Aggregate Metrics

| Metric | Before | After | Delta | Change | Verdict |
|--------|--------|-------|-------|--------|---------|
| mean_hit@1 | 0.6518 | 0.5179 | -0.1339 | -20.5% | REGRESSED |
| mean_hit@10 | 0.8750 | 0.8036 | -0.0714 | -8.2% | REGRESSED |
| mean_hit@3 | 0.8125 | 0.6964 | -0.1161 | -14.3% | REGRESSED |
| mean_hit@5 | 0.8571 | 0.7500 | -0.1071 | -12.5% | REGRESSED **BROKE GATE** |
| mean_ndcg@1 | 0.6518 | 0.5179 | -0.1339 | -20.5% | REGRESSED |
| mean_ndcg@10 | 0.7383 | 0.6406 | -0.0978 | -13.2% | REGRESSED |
| mean_ndcg@3 | 0.7467 | 0.6200 | -0.1267 | -17.0% | REGRESSED |
| mean_ndcg@5 | 0.7497 | 0.6359 | -0.1138 | -15.2% | REGRESSED |
| mean_precision@1 | 0.6518 | 0.5179 | -0.1339 | -20.5% | REGRESSED |
| mean_precision@10 | 0.1973 | 0.1330 | -0.0643 | -32.6% | REGRESSED |
| mean_precision@3 | 0.4226 | 0.3125 | -0.1101 | -26.1% | REGRESSED |
| mean_precision@5 | 0.3321 | 0.2268 | -0.1054 | -31.7% | REGRESSED |
| mean_recall@1 | 0.1628 | 0.2812 | +0.1185 | +72.8% | IMPROVED |
| mean_recall@10 | 0.4414 | 0.6250 | +0.1836 | +41.6% | IMPROVED |
| mean_recall@3 | 0.2939 | 0.4598 | +0.1659 | +56.5% | IMPROVED |
| mean_recall@5 | 0.3775 | 0.5491 | +0.1716 | +45.4% | IMPROVED |
| mean_rr | 0.7395 | 0.6149 | -0.1246 | -16.8% | REGRESSED |

## Per-Category Changes (Key Metrics)

| Category | Metric | Before | After | Delta |
|----------|--------|--------|-------|-------|
| adversarial | mean_rr | 0.6250 | 0.4062 | -0.2188 |
| adversarial | mean_recall@5 | 0.3125 | 0.6667 | +0.3542 |
| comparison | mean_rr | 0.7576 | 0.5265 | -0.2311 |
| comparison | mean_recall@5 | 0.3909 | 0.4848 | +0.0939 |
| comparison | mean_hit@5 | 0.9091 | 0.7273 | -0.1818 |
| factual | mean_rr | 0.8302 | 0.7112 | -0.1190 |
| factual | mean_recall@5 | 0.4388 | 0.6357 | +0.1969 |
| factual | mean_hit@5 | 0.9535 | 0.8372 | -0.1163 |
| multi_chunk | mean_rr | 0.7454 | 0.6497 | -0.0957 |
| multi_chunk | mean_recall@5 | 0.4000 | 0.5093 | +0.1093 |
| multi_chunk | mean_hit@5 | 0.8889 | 0.7222 | -0.1667 |
| negation | mean_rr | 0.9444 | 0.6852 | -0.2593 |
| negation | mean_recall@5 | 0.3778 | 0.5556 | +0.1778 |
| negation | mean_hit@5 | 1.0000 | 0.8889 | -0.1111 |
| paraphrased | mean_rr | 0.5565 | 0.5339 | -0.0226 |
| paraphrased | mean_recall@5 | 0.2143 | 0.4524 | +0.2381 |
| table | mean_rr | 0.5064 | 0.4256 | -0.0808 |
| table | mean_recall@5 | 0.3282 | 0.4359 | +0.1077 |
| table | mean_hit@5 | 0.6923 | 0.6154 | -0.0769 |

## Per-Query Hit@5 Changes

**Improvements (3 queries gained Hit@5):**
- **ml_adversarial_001** [adversarial]: What hyperparameters does the Normal Equation require for training?
- **ml_table_005** [table]: What architecture did DeepMind use for its DQN to play Atari games?
- **pa_table_003** [table]: What are the different columns available in the SongBook list, and how can you s

**Regressions (15 queries lost Hit@5):**
- **je_comparison_001** [comparison]: Compare how Rochester and St. John Rivers each proposed to Jane and her response
- **je_factual_002** [factual]: How did Jane's parents die and when?
- **je_factual_004** [factual]: What was Jane's salary as a governess at Thornfield Hall?
- **je_factual_005** [factual]: What is the name of Mr. Rochester's horse and his dog?
- **je_factual_014** [factual]: What happened to Mr. Mason when he was attacked on the third storey of Thornfiel
- **je_multi_003** [multi_chunk]: Describe the sequence of events that led to the interruption of Jane and Rochest
- **je_negation_002** [negation]: Was Blanche Ingram genuinely in love with Rochester?
- **je_table_004** [table]: What were the key locations and their distances mentioned in the novel relative 
- **je_table_005** [table]: What were the different monetary amounts mentioned throughout Jane's story?
- **ml_multi_001** [multi_chunk]: Compare the performance of different models on the California housing dataset in
- **pa_adversarial_003** [adversarial]: What is the maximum polyphony of the Pa1000 when all effects are active?
- **pa_comparison_004** [comparison]: How do insert effects (IFX) differ from master effects (MFX) in the Pa1000?
- **pa_factual_012** [factual]: What are the two USB ports available on the KORG Pa1000 for MIDI communication?
- **pa_multi_002** [multi_chunk]: Explain the full process of creating a new SongBook Entry on the Pa1000, includi
- **pa_table_002** [table]: What are the SongBook Entry type icons and their meanings on the Pa1000?

**Net: -12**

## Recommendation

**REVERT — mean_hit@5 dropped below threshold (0.7500 < 0.85)**