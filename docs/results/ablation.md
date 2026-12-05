### Ablation of pipeline components (test split, dense = bge-small)

| system                    | fusion   | rerank   | rewrite   |   R@5 |   R@20 |   R@100 |   MRR |   nDCG@10 |   ms/query |
|:--------------------------|:---------|:---------|:----------|------:|-------:|--------:|------:|----------:|-----------:|
| BM25 only                 | False    | none     | False     |  47.5 |   60.3 |    73.7 |  37.1 |      40.4 |        0.8 |
| dense only                | False    | none     | False     |  51.4 |   65.6 |    79.9 |  40.3 |      43.6 |       12.3 |
| hybrid (RRF)              | True     | none     | False     |  58.7 |   71.7 |    82.3 |  47.5 |      51.3 |       12.2 |
| dense + rerank            | False    | CE fused | False     |  55.4 |   68.2 |    79.9 |  45.2 |      48.4 |     2058.9 |
| hybrid + rerank (CE only) | True     | CE only  | False     |  55.3 |   72.2 |    82.3 |  45   |      48.7 |      891.9 |
| hybrid + rerank           | True     | CE fused | False     |  63.3 |   72.6 |    82.3 |  50.3 |      53.9 |       12.1 |
