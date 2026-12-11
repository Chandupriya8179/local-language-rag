# Evaluation report (tfidf_extractive)

Questions: 24

| Group | recall@1 | recall@3 | mrr | faithfulness | answer_has_key_fact |
|---|---|---|---|---|---|
| all | 0.96 | 0.96 | 0.96 | 1.00 | 0.96 |
| en | 0.83 | 0.83 | 0.83 | 1.00 | 0.83 |
| hi | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| ta | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| te | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

Questions where the right scheme was NOT ranked first: 1
- [en] How can a woman get a free lawyer?  -> got ['smam', 'ayushman', 'kcc'], wanted legal_aid
