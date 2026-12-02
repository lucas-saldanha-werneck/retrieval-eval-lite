import argparse
import json
import sys
from pathlib import Path

from .metrics import recall_at_k, reciprocal_rank
from .retrievers import BM25Retriever, NgramRetriever, rrf_fuse


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def evaluate(corpus: list[dict], golden: list[dict], k: int = 3) -> dict:
    docs = {d["id"]: d["text"] for d in corpus}
    for g in golden:
        missing = set(g["relevant"]) - set(docs)
        if missing:
            raise ValueError(f"golden question {g['id']!r} points to unknown docs: {sorted(missing)}")
    bm25, ngram = BM25Retriever(docs), NgramRetriever(docs)
    systems = {
        "bm25": lambda q: bm25.search(q, 10),
        "ngram": lambda q: ngram.search(q, 10),
        "rrf": lambda q: rrf_fuse([bm25.search(q, 10), ngram.search(q, 10)], 10),
    }
    result = {"k": k, "n_questions": len(golden), "systems": {}, "misses": {}}
    for name, run in systems.items():
        rec, rr, misses = [], [], []
        for g in golden:
            ranked, rel = run(g["question"]), set(g["relevant"])
            rec.append(recall_at_k(ranked, rel, k))
            rr.append(reciprocal_rank(ranked, rel))
            if rec[-1] == 0:
                misses.append(g["id"])
        result["systems"][name] = {f"recall@{k}": sum(rec) / len(rec), "mrr": sum(rr) / len(rr)}
        result["misses"][name] = misses
    return result


def render(result: dict) -> str:
    k = result["k"]
    lines = [f"questions: {result['n_questions']}", "", f"{'system':<8} {'recall@'+str(k):>9} {'mrr':>7}"]
    for name, m in result["systems"].items():
        lines.append(f"{name:<8} {m[f'recall@{k}']:>9.2f} {m['mrr']:>7.2f}")
    lines.append("")
    for name, ids in result["misses"].items():
        lines.append(f"{name} found nothing in top {k} for: {', '.join(ids) or '-'}")
    return "\n".join(lines)


def main(argv=None) -> int:
    root = Path(__file__).resolve().parents[2] / "data"
    p = argparse.ArgumentParser(description="Compare BM25, a toy vector retriever and RRF on a golden set.")
    p.add_argument("--corpus", type=Path, default=root / "corpus.jsonl")
    p.add_argument("--golden", type=Path, default=root / "golden.jsonl")
    p.add_argument("-k", type=int, default=3)
    p.add_argument("--json", action="store_true")
    a = p.parse_args(argv)
    result = evaluate(load_jsonl(a.corpus), load_jsonl(a.golden), a.k)
    print(json.dumps(result, indent=2) if a.json else render(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
