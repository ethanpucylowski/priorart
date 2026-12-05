### Embedding model comparison (dense retrieval only, test split)

| system          |   index_build_s | device   |   R@5 |   R@20 |   R@100 |   MRR |   nDCG@10 |   ms/query |
|:----------------|----------------:|:---------|------:|-------:|--------:|------:|----------:|-----------:|
| dense:bge-small |          3887.1 | cpu      |  51.4 |   65.6 |    79.9 |  40.3 |      43.6 |       11.8 |
| dense:minilm    |          4230.9 | cpu      |  40.7 |   57.2 |    74   |  31.8 |      35   |        6.5 |
