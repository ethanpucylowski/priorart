### Reproducing LitSearch BM25 (Table 3, all 597 queries, raw corpus)

| system                                  |   inline_broad_R@20 |   inline_spec_R@5 |   inline_spec_R@20 |   author_broad_R@20 |   author_spec_R@5 |   author_spec_R@20 |   avg_broad_R@20 |   avg_spec_R@5 |   max |Δ| vs paper |
|:----------------------------------------|--------------------:|------------------:|-------------------:|--------------------:|------------------:|-------------------:|-----------------:|---------------:|-------------------:|
| LitSearch paper (reported)              |                37.4 |              38.5 |               55.8 |                48.6 |              62.6 |               73.5 |             39.9 |           50   |                0   |
| ours: bm25(k1=1.5,b=0.75,nostem,nostop) |                41.5 |              40   |               57.8 |                51.4 |              60.7 |               74.4 |             43.7 |           49.9 |                4.1 |
| ours: bm25(k1=1.2,b=0.75,nostem,nostop) |                41.5 |              40   |               58.2 |                51.4 |              63   |               74.4 |             43.7 |           51   |                4.1 |
| ours: bm25(k1=0.9,b=0.4,nostem,nostop)  |                39.8 |              39.4 |               54.8 |                57.1 |              64   |               75.8 |             43.7 |           51.1 |                8.5 |
| ours: bm25(k1=0.9,b=0.4)                |                39.9 |              43.1 |               56.3 |                65.7 |              64.9 |               75.8 |             45.7 |           53.5 |               17.1 |

Column groups follow the paper: inline-citation vs author-written questions; broad questions use R@20, specific use R@5 and R@20. The author-broad cell has only 35 queries, so one query moves it by 2.9 points.
