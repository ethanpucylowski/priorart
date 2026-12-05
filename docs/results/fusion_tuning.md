### Fusion and reranking hyper-parameters (dev split, reranker ms-marco-MiniLM-L6-v2)

| system        | weights_bm25_dense   |   k_rrf |   R@5 |   R@20 |   R@100 |   MRR |   nDCG@10 |   ms/query | reranker              |   rerank_depth | ce_fuse_weight   |
|:--------------|:---------------------|--------:|------:|-------:|--------:|------:|----------:|-----------:|:----------------------|---------------:|:-----------------|
| hybrid        | 1,1                  |      10 |  55.6 |   72.5 |    83.5 |  46.5 |      49.8 |       13.3 | nan                   |            nan | nan              |
| hybrid        | 1,1                  |      60 |  53.9 |   72   |    83.5 |  44.6 |      48.2 |       12.6 | nan                   |            nan | nan              |
| hybrid        | 1,2                  |      10 |  49.8 |   70.8 |    83.2 |  44.6 |      47.4 |       12.8 | nan                   |            nan | nan              |
| hybrid        | 1,2                  |      60 |  55.9 |   68.6 |    81.8 |  45.8 |      48.5 |       12.6 | nan                   |            nan | nan              |
| hybrid        | 2,1                  |      10 |  52.2 |   70   |    81.2 |  44.8 |      46.8 |       12.1 | nan                   |            nan | nan              |
| hybrid        | 2,1                  |      60 |  54.9 |   70   |    79.8 |  44.8 |      48.1 |       12.7 | nan                   |            nan | nan              |
| hybrid>rerank | nan                  |     nan |  55.2 |   72.5 |    83.5 |  43.8 |      47.5 |      902.9 | ms-marco-MiniLM-L6-v2 |             20 | CE only          |
| hybrid>rerank | nan                  |     nan |  57.6 |   72.5 |    83.5 |  48.5 |      51.3 |       12.4 | ms-marco-MiniLM-L6-v2 |             20 | 0.5              |
| hybrid>rerank | nan                  |     nan |  57.6 |   72.5 |    83.5 |  47.9 |      51.8 |       12.7 | ms-marco-MiniLM-L6-v2 |             20 | 1.0              |
| hybrid>rerank | nan                  |     nan |  56.3 |   72.5 |    83.5 |  45.5 |      49.7 |       12.2 | ms-marco-MiniLM-L6-v2 |             20 | 2.0              |
| hybrid>rerank | nan                  |     nan |  54.2 |   71.4 |    83.5 |  43.1 |      47.1 |     1495   | ms-marco-MiniLM-L6-v2 |             50 | CE only          |
| hybrid>rerank | nan                  |     nan |  56.9 |   74.1 |    83.5 |  48.7 |      51.9 |       13   | ms-marco-MiniLM-L6-v2 |             50 | 0.5              |
| hybrid>rerank | nan                  |     nan |  56.9 |   75.8 |    83.5 |  48.2 |      51.5 |       14.6 | ms-marco-MiniLM-L6-v2 |             50 | 1.0              |
| hybrid>rerank | nan                  |     nan |  56.9 |   75.1 |    83.5 |  45.5 |      49.6 |       12.8 | ms-marco-MiniLM-L6-v2 |             50 | 2.0              |
| hybrid>rerank | nan                  |     nan |  53.5 |   70.7 |    83.5 |  43   |      47.2 |     2232.4 | ms-marco-MiniLM-L6-v2 |            100 | CE only          |
| hybrid>rerank | nan                  |     nan |  56.9 |   75.4 |    83.5 |  48.7 |      52.2 |       12.4 | ms-marco-MiniLM-L6-v2 |            100 | 0.5              |
| hybrid>rerank | nan                  |     nan |  56.3 |   75.8 |    83.5 |  48.2 |      51.8 |       12.9 | ms-marco-MiniLM-L6-v2 |            100 | 1.0              |
| hybrid>rerank | nan                  |     nan |  56.3 |   74.4 |    83.5 |  45.4 |      48.8 |       13.1 | ms-marco-MiniLM-L6-v2 |            100 | 2.0              |

ms/query for rerank rows is not comparable: scores are cached across settings.
