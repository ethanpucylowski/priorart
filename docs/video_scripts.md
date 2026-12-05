# Video outlines

Record both with your own voice; these are outlines, not scripts to read.

## Demo video (3–5 min, non-specialist audience, **no code**)

| Time | Show | Say (gist) |
|---|---|---|
| 0:00–0:30 | Title slide | Every research project starts with "has someone done this already?" Students usually find out late, after weeks of work. |
| 0:30–1:00 | Google Scholar search for an idea phrased in plain words, poor results | Search engines match words; a student's words are not the field's words. The LitSearch paper found Google Search trails the best research retriever by 32 points. |
| 1:00–3:00 | The app: type an idea (the knowledge-distillation example works well), show the verdict, the overlap cards, "how they did it", and the suggestions | Walk through what each part tells the student. Show a second, more novel idea and a "no close match found" verdict. |
| 3:00–3:45 | One slide: a bar chart (BM25 → hybrid → + reranking → + rewriting) | Each piece of the system finds noticeably more of the right papers. Give the single headline number. |
| 3:45–4:15 | Limitations slide | Covers ML/NLP papers; the judgement is only as good as the abstracts; it's a starting point, not a substitute for reading. |

## Technical walkthrough (5–10 min, ML-engineer audience)

1. **Repo tour (30 s).** `src/priorart/` modules, `scripts/` entry points, `docs/results/`.
2. **Data (1 min).** LitSearch corpus and queries; the cleaning problems found
   (empty abstracts, run-on abstracts) and the honest result that cleaning
   barely moved the benchmark; the dev/test split and why.
3. **Reproduction (45 s).** BM25 matches the paper's 50.0 R@5 (49.9) once
   tokenization matches; stemming adds about 3 points, so implementation
   details matter.
4. **Retrieval architecture (2 min).** *Explain the mechanisms; this earns the
   "beyond surface-level" rubric item.*
   - Bi-encoder: each paper becomes one vector offline; a query is one forward
     pass plus an inner product. It's fast but compresses everything into 384
     numbers.
   - Cross-encoder: query and paper are concatenated, so every query token
     attends to every paper token through all layers. It's far more precise,
     but needs one forward pass per candidate, which is why it only reranks
     the top 50.
   - RRF: rank-based fusion and why scores can't simply be added.
5. **Fine-tuning (2 min).** Citation pairs + BM25 hard negatives; the
   MultipleNegativesRankingLoss formula (InfoNCE: softmax over in-batch
   candidates, temperature = 1/scale); why the no-duplicates sampler matters;
   the leakage exclusion; training curves; the sweep table and which design
   choice mattered most.
6. **LLM layer (1 min).** Three rewrite prompts compared on dev; the report
   prompt, JSON schema and the hallucination guard.
7. **Results (1.5 min).** Ablation table + significance; comparison with
   published systems; idea-pitch results; one or two error-analysis findings.
8. **Production (30 s).** Caching, rate limiting, logging, graceful
   degradation (show the app working with no API key); latency per stage.
9. **What was hard (30 s).** Pick your real ones (memory with the full-text
   corpus, matching the paper's BM25, false negatives in hard-negative mining).
