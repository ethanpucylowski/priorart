# AI attribution: drafted with Claude (Anthropic, Claude Opus 5.5) and reviewed by the author. See ATTRIBUTION.md.
"""PriorArt web app (Gradio).

Run locally:   python app/app.py          then open http://localhost:7860
Environment:   ANTHROPIC_API_KEY (needed for query rewriting + report)
               PRIORART_EMBEDDER  (default bge-small; or a fine-tuned checkpoint path)
"""

from __future__ import annotations

import html
import logging
import sys
from pathlib import Path

import gradio as gr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from priorart.service import InputError, PriorArtService, RateLimitError, SearchOptions  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
SERVICE = PriorArtService()

VERDICT_STYLE = {
    "already_done": ("#b42318", "Very likely already done"),
    "closely_related_work_exists": ("#c4320a", "Closely related work exists"),
    "partially_explored": ("#b54708", "Partially explored"),
    "appears_novel": ("#027a48", "No close match found in these papers"),
    "unknown": ("#475467", "Could not judge"),
}
OVERLAP_LABEL = {"same_idea": "Same idea", "high": "High overlap", "partial": "Partial overlap", "low": "Low"}

EXAMPLES = [
    "Use a small language model to detect when a summarization model makes up facts that aren't in the source document, at the level of individual sentences.",
    "Fine-tune a vision-language model so blind users can ask questions about photos of medicine labels and get the dosage read back.",
    "Compress a large BERT model into a much smaller one without using any task-specific data, so the small model works on any downstream task.",
    "Build a dataset of code-switched Hindi-English tweets and train a sentiment classifier that handles both languages in the same sentence.",
]


def _esc(s: str) -> str:
    return html.escape(s or "")


def _paper_link(p: dict) -> str:
    year = f" ({p['year']})" if p.get("year") else ""
    tag = " <span class='tag'>recent · OpenAlex</span>" if p.get("source") == "openalex" else ""
    return f"<a href='{_esc(p['url'])}' target='_blank'>{_esc(p['title'])}</a>{year}{tag}"


def render_report(rep: dict) -> str:
    color, label = VERDICT_STYLE.get(rep.get("verdict", "unknown"), VERDICT_STYLE["unknown"])
    out = [f"<div class='verdict' style='border-color:{color}'><div class='vlabel' style='color:{color}'>{label}</div>"
           f"<p>{_esc(rep.get('verdict_explanation', ''))}</p></div>"]
    for i, item in enumerate(rep.get("papers", []), start=1):
        p = item["paper"]
        out.append(
            f"<div class='card'><div class='ctitle'>{i}. {_paper_link(p)} "
            f"<span class='ov'>{OVERLAP_LABEL.get(item.get('overlap'), item.get('overlap', ''))}</span></div>"
            f"<p><b>Overlap:</b> {_esc(item.get('what_overlaps', ''))}</p>"
            f"<p><b>How they did it:</b> {_esc(item.get('how_they_did_it', ''))}</p>"
            f"<p><b>How your idea differs:</b> {_esc(item.get('difference_from_idea', ''))}</p></div>")
    gaps = rep.get("gaps_and_suggestions") or []
    if gaps:
        out.append("<h4>Ways to make your project distinct</h4><ul>" +
                   "".join(f"<li>{_esc(g)}</li>" for g in gaps) + "</ul>")
    return "".join(out)


def render_results(papers: list[dict]) -> str:
    rows = []
    for i, p in enumerate(papers, start=1):
        abstract = " ".join(p["abstract"].split()[:70]) + ("…" if len(p["abstract"].split()) > 70 else "")
        rows.append(f"<div class='res'><div class='ctitle'>{i}. {_paper_link(p)}</div>"
                    f"<p class='abs'>{_esc(abstract)}</p></div>")
    return "".join(rows)


def run(idea: str, use_rewrite: bool, use_live: bool, make_report: bool, use_llm_rerank: bool, k: int,
        request: gr.Request | None = None):
    client = (request.client.host if request and request.client else "anon")
    try:
        res = SERVICE.search(idea, SearchOptions(k=int(k), rewrite=use_rewrite, live=use_live, llm_rerank=use_llm_rerank),
                             client_key=client)
    except (InputError, RateLimitError) as e:
        raise gr.Error(str(e))
    except Exception:
        logging.exception("search failed")
        raise gr.Error("Something went wrong while searching. Please try again.")

    timings = dict(res.timings_ms)
    report_html = ""
    warnings = list(res.warnings)
    if make_report and res.papers:
        try:
            rep, ms = SERVICE.report(idea, res.papers)
            timings["report"] = ms
            report_html = render_report(rep)
        except Exception as e:
            logging.exception("report failed")
            msg = str(e) if isinstance(e, RuntimeError) and "ANTHROPIC_API_KEY" in str(e) else \
                f"The written analysis is unavailable ({type(e).__name__})."
            warnings.append(msg + " The papers below are still ranked by relevance.")

    warn_html = "".join(f"<div class='warn'>{_esc(w)}</div>" for w in warnings)
    timing_md = " · ".join(f"{k} {v:.0f} ms" for k, v in timings.items())
    rewrite_md = f"**Expanded search query:** {res.rewritten_query}" if res.rewritten_query else ""
    return warn_html + report_html, render_results(res.papers), rewrite_md, f"⏱ {timing_md}"


CSS = """
.verdict{border-left:6px solid;padding:10px 14px;margin:6px 0 14px;background:var(--block-background-fill)}
.vlabel{font-weight:700;font-size:1.15em}
.card,.res{padding:8px 12px;margin:8px 0;border:1px solid var(--border-color-primary);border-radius:8px}
.ctitle{font-weight:600}.ov{font-size:.8em;padding:1px 8px;border-radius:10px;background:var(--background-fill-secondary);margin-left:6px}
.tag{font-size:.75em;color:#6941c6;margin-left:4px}.abs{font-size:.9em;opacity:.85}
.warn{background:#fffaeb;color:#93370d;padding:6px 10px;border-radius:6px;margin:4px 0}
"""

with gr.Blocks(title="PriorArt: has my research idea been done?") as demo:
    gr.Markdown("# PriorArt\nDescribe a research project idea in plain language. PriorArt finds the most "
                "similar published papers, tells you whether the idea has already been done, and summarizes "
                "how others approached it.")
    with gr.Row():
        with gr.Column(scale=3):
            idea = gr.Textbox(label="Your research idea", lines=5,
                              placeholder="e.g. Detect hallucinated sentences in abstractive summaries using a small model…")
            gr.Examples(EXAMPLES, inputs=idea)
        with gr.Column(scale=1):
            use_rewrite = gr.Checkbox(True, label="Expand my query with Claude")
            use_live = gr.Checkbox(True, label="Include recent papers (OpenAlex)")
            make_report = gr.Checkbox(True, label="Write a prior-work analysis")
            use_llm_rerank = gr.Checkbox(False, label="Re-rank top 20 with Claude (slower)")
            k = gr.Slider(5, 20, value=10, step=1, label="Papers to show")
            go = gr.Button("Search prior work", variant="primary")
    timing = gr.Markdown()
    report = gr.HTML()
    with gr.Accordion("All retrieved papers", open=True):
        results = gr.HTML()
    rewritten = gr.Markdown()
    go.click(run, [idea, use_rewrite, use_live, make_report, use_llm_rerank, k], [report, results, rewritten, timing],
             concurrency_limit=4)

if __name__ == "__main__":
    demo.queue(max_size=32).launch(server_name="0.0.0.0", css=CSS)
