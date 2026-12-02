import json
import pytest

from retrieval_eval.cli import evaluate, load_jsonl, main, render
from retrieval_eval.metrics import recall_at_k, reciprocal_rank
from retrieval_eval.retrievers import BM25Retriever, NgramRetriever, rrf_fuse
from retrieval_eval.text import char_ngrams, normalize, tokens

DOCS = {"a": "red apple pie", "b": "blue car engine", "c": "configuração do motor"}


def test_normalize_strips_accents():
    assert normalize("Configuração") == "configuracao"
    assert tokens("Olá, mundo! 429") == ["ola", "mundo", "429"]


def test_char_ngrams_short_and_long():
    assert char_ngrams("a") == ["^a$"]
    assert char_ngrams("abc") == ["^ab", "abc", "bc$"]


def test_recall_and_rr():
    assert recall_at_k(["x", "a", "b"], {"a", "z"}, 2) == 0.5
    assert reciprocal_rank(["x", "a"], {"a"}) == 0.5
    assert reciprocal_rank(["x"], {"a"}) == 0.0
    with pytest.raises(ValueError):
        recall_at_k(["a"], set(), 1)


def test_bm25_finds_keyword_and_ignores_accents():
    r = BM25Retriever(DOCS)
    assert r.search("apple")[0] == "a"
    assert r.search("configuracao")[0] == "c"
    assert r.search("zzz") == []


def test_ngram_survives_word_ending_change():
    r = NgramRetriever(DOCS)
    assert r.search("engines")[0] == "b"


def test_rrf_prefers_docs_in_both_lists():
    assert rrf_fuse([["x", "y", "z"], ["y", "x", "w"]])[:2] == ["x", "y"]
    assert rrf_fuse([["x", "y"], ["z", "y"]])[0] == "y"


def test_evaluate_rejects_unknown_doc():
    with pytest.raises(ValueError, match="unknown docs"):
        evaluate([{"id": "a", "text": "x"}], [{"id": "q", "question": "x", "relevant": ["nope"]}])


def test_evaluate_small_set():
    golden = [{"id": "q1", "question": "apple", "relevant": ["a"]}]
    res = evaluate([{"id": k, "text": v} for k, v in DOCS.items()], golden, k=1)
    assert res["systems"]["bm25"]["recall@1"] == 1.0
    assert res["misses"]["bm25"] == []
    assert "bm25" in render(res)


def test_shipped_data_is_consistent_and_scores_are_stable():
    res = evaluate(load_jsonl(__import__("pathlib").Path("data/corpus.jsonl")),
                   load_jsonl(__import__("pathlib").Path("data/golden.jsonl")), k=3)
    assert res["n_questions"] == 20
    for m in res["systems"].values():
        assert 0.0 <= m["recall@3"] <= 1.0 and 0.0 <= m["mrr"] <= 1.0
    assert res["systems"]["ngram"]["recall@3"] >= 0.9
    assert "q20" in res["misses"]["bm25"]  # vocabulary mismatch: 'yearly' vs 'annual'


def test_cli_json(capsys):
    assert main(["--json", "-k", "3"]) == 0
    assert json.loads(capsys.readouterr().out)["k"] == 3
