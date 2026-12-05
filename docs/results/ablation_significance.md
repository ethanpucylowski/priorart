### Paired bootstrap of each component (test split)

| comparison                               | metric   |   Δ (points) | 95% CI      | significant   |
|:-----------------------------------------|:---------|-------------:|:------------|:--------------|
| BM25 only → hybrid (RRF)                 | R@5      |         11.2 | [7.9, 14.8] | True          |
| BM25 only → hybrid (RRF)                 | nDCG@10  |         10.9 | [8.5, 13.3] | True          |
| dense only → hybrid (RRF)                | R@5      |          7.3 | [3.8, 10.7] | True          |
| dense only → hybrid (RRF)                | nDCG@10  |          7.7 | [5.1, 10.2] | True          |
| hybrid (RRF) → hybrid + rerank (CE only) | R@5      |         -3.4 | [-6.9, 0.0] | False         |
| hybrid (RRF) → hybrid + rerank (CE only) | nDCG@10  |         -2.6 | [-5.3, 0.0] | False         |
| hybrid (RRF) → hybrid + rerank           | R@5      |          4.6 | [2.4, 6.7]  | True          |
| hybrid (RRF) → hybrid + rerank           | nDCG@10  |          2.6 | [1.5, 3.8]  | True          |
| dense only → dense + rerank              | R@5      |          4   | [1.6, 6.4]  | True          |
| dense only → dense + rerank              | nDCG@10  |          4.8 | [3.1, 6.5]  | True          |
