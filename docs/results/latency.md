### Service latency per stage (30 test queries, caches bypassed; x86_64, 2 CPUs)

| configuration                    | stage    |   p50 ms |   p95 ms |
|:---------------------------------|:---------|---------:|---------:|
| hybrid (no rerank)               | bm25     |      1.5 |      3.4 |
| hybrid (no rerank)               | dense    |     36   |     46.3 |
| hybrid (no rerank)               | total    |     38   |     48   |
| hybrid + CE rerank@50            | bm25     |      1.4 |      2.2 |
| hybrid + CE rerank@50            | dense    |     34.5 |     39.9 |
| hybrid + CE rerank@50            | rerank   |   2132.2 |   2357.8 |
| hybrid + CE rerank@50            | total    |   2167.8 |   2397   |
| hybrid + CE rerank@50 + OpenAlex | bm25     |      1.5 |      2   |
| hybrid + CE rerank@50 + OpenAlex | dense    |     35.2 |     43.7 |
| hybrid + CE rerank@50 + OpenAlex | openalex |    679.8 |   1009.9 |
| hybrid + CE rerank@50 + OpenAlex | rerank   |   3026.4 |   3344.6 |
| hybrid + CE rerank@50 + OpenAlex | total    |   3781.2 |   4298.5 |
