### Effect of corpus cleaning (test split)

| system          | corpus   |   R@5 |   R@20 |   R@100 |   MRR |   nDCG@10 |   ms/query |
|:----------------|:---------|------:|-------:|--------:|------:|----------:|-----------:|
| bm25            | raw      |  48.4 |   61.2 |    74.5 |  38   |      41.2 |        0.7 |
| bm25            | clean    |  47.5 |   60.3 |    73.7 |  37.1 |      40.4 |        0.7 |
| dense:minilm    | clean    |  40.7 |   57.2 |    74   |  31.8 |      35   |        6.7 |
| dense:bge-small | clean    |  51.4 |   65.6 |    79.9 |  40.3 |      43.6 |       11.4 |

Cleaning recovers abstracts for 7,979 papers and titles for 6,077, and truncates 1,605 run-on abstracts. See docs/results/cleaning_report.json.
