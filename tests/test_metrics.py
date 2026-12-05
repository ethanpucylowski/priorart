# AI attribution: drafted with Claude (Anthropic, Claude Opus 5.5) and reviewed by the author. See ATTRIBUTION.md.
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from priorart.metrics import ndcg_at_k, recall_at_k, reciprocal_rank  # noqa: E402
from priorart.retrieval import reciprocal_rank_fusion  # noqa: E402
from priorart.data import abstract_from_full_text, clean_title, normalize_text, title_from_full_text  # noqa: E402


def test_recall():
    assert recall_at_k([1, 2, 3], {3, 9}, 3) == 0.5
    assert recall_at_k([1, 2, 3], {3}, 2) == 0.0


def test_mrr():
    assert reciprocal_rank([5, 6, 7], {7}) == 1 / 3
    assert reciprocal_rank([5, 6, 7], {8}) == 0.0


def test_ndcg_perfect_and_partial():
    assert ndcg_at_k([1, 2, 3], {1, 2}, 10) == 1.0
    expected = (1 / math.log2(3)) / (1 + 1 / math.log2(3))
    assert math.isclose(ndcg_at_k([9, 1, 8], {1, 2}, 10), expected)


def test_rrf_prefers_consensus():
    a = [(1, 10.0), (2, 9.0), (3, 8.0)]
    b = [(3, 0.9), (1, 0.8), (4, 0.7)]
    fused = [d for d, _ in reciprocal_rank_fusion([a, b])]
    assert fused[:2] == [1, 3]


def test_cleaning_helpers():
    assert normalize_text("lan-\nguage  mod­el ﬁne") .startswith("language")
    full = "My Great Title\n\nAuthor A\n\nAbstract\nWe propose X.\n\n1 Introduction\nBlah"
    assert abstract_from_full_text(full) == "We propose X."
    assert title_from_full_text(full) == "My Great Title"
    assert title_from_full_text("19 Oct 2023\n\nJane Doe\n") == ""
    assert clean_title("Preprint. Under review. DEEP NETS FOR GRAPHS") == "Deep Nets for Graphs"
    assert clean_title("Preprint Is All You Need") == "Preprint Is All You Need"
    assert clean_title("December 7, 2022") == ""
