### Comparison with published LitSearch systems

| system                            |   inline_broad_R@20 |   inline_spec_R@5 |   inline_spec_R@20 |   author_broad_R@20 |   author_spec_R@5 |   author_spec_R@20 |   avg_broad_R@20 |   avg_spec_R@5 |
|:----------------------------------|--------------------:|------------------:|-------------------:|--------------------:|------------------:|-------------------:|-----------------:|---------------:|
| BM25 (paper)                      |                37.4 |              38.5 |               55.8 |                48.6 |              62.6 |               73.5 |             39.9 |           50   |
| GTR-T5-large (paper)              |                45.7 |              38.5 |               51.5 |                37.1 |              40.8 |               55.9 |             43.8 |           39.6 |
| Instructor-XL (paper)             |                56.3 |              48.9 |               60   |                57.1 |              55.9 |               70.1 |             56.5 |           52.3 |
| E5-large-v2 (paper)               |                55.8 |              50.4 |               63.9 |                54.3 |              62.6 |               75.8 |             55.4 |           56.2 |
| GritLM-7B (paper)                 |                69.7 |              67.7 |               77.9 |                74.3 |              82.5 |               89.1 |             70.8 |           74.8 |
| GPT-4o rerank (w/ GritLM) (paper) |                74.7 |              73.2 |               79.9 |                77.1 |              85.8 |               92.4 |             75.3 |           79.2 |
| ours: BM25 only (test)            |                41.7 |              40.5 |               55.2 |                66.7 |              65.4 |               75.5 |             47.4 |           52.4 |
| ours: dense only (test)           |                58.1 |              50.6 |               67.2 |                63   |              56.6 |               68.6 |             59.3 |           53.5 |
| ours: hybrid RRF (test)           |                56.9 |              54.3 |               70.4 |                70.4 |              71.7 |               81.8 |             60   |           62.6 |
| ours: hybrid + rerank (test)      |                55.9 |              59.8 |               70.4 |                74.1 |              76.1 |               84.3 |             60.1 |           67.6 |

Published rows use all 597 queries; ours use the 450-query test split (the other 147 were used for tuning). Our dense model is bge-small (33M parameters); GritLM-7B has 7B.
