"""Evaluate retrieval and answer quality against a labelled QA set.

    python eval/run_eval.py                 # uses the current RAG_* settings
    python eval/run_eval.py --k 3

Metrics:
  hit@k         the expected source document appears in the top-k retrieved chunks
  MRR           mean reciprocal rank of the first chunk from the expected source
  answer match  the generated answer contains the expected key fact
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag_chatbot.config import Settings  # noqa: E402
from rag_chatbot.service import KnowledgeBase  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--docs", default=str(ROOT / "sample_docs"))
    parser.add_argument("--qa", default=str(ROOT / "eval" / "qa_set.json"))
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        settings = Settings(data_dir=Path(tmp), top_k=args.k)
        kb = KnowledgeBase(settings)
        kb.ingestion.ingest_directory(args.docs)
        qa = json.loads(Path(args.qa).read_text())

        hits, rr, matches = 0, 0.0, 0
        for item in qa:
            chunks = kb.chain.retrieve(item["question"])
            sources = [c.document.metadata["source"] for c in chunks]
            rank = next((i + 1 for i, s in enumerate(sources) if s == item["expected_source"]), None)
            hits += rank is not None
            rr += 1 / rank if rank else 0
            answer = kb.chain.ask(item["question"]).answer
            ok = item["expected_answer_contains"].lower() in answer.lower()
            matches += ok
            print(f"{'✓' if rank else '✗'} {'✓' if ok else '✗'}  rank={rank}  {item['question']}")

        n = len(qa)
        print(f"\nmode={kb.chain.mode} embeddings={settings.embedding_provider} chunks={kb.index.size}")
        print(f"hit@{args.k}: {hits / n:.2%}   MRR: {rr / n:.3f}   answer match: {matches / n:.2%}")


if __name__ == "__main__":
    main()
