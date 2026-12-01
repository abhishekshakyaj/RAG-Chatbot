"""
RAG Evaluation Script — Chat-with-PDF v2
=========================================

Runs evaluation questions against the running RAG API and scores:
  - Retrieval: Were any sources returned?
  - Citation:  Does the answer contain [Source: ...] references?
  - Refusal:   Did the system correctly say "not found" for absent-answer questions?
  - Latency:   End-to-end response time

Usage:
  1. Start the server:
       python run.py

  2. Upload at least one document via the UI or API.

  3. Run evaluation:
       python evaluation/evaluate.py

  4. Optional — use LLM judge for answer quality:
       python evaluation/evaluate.py --llm-judge

NOTE: This script hits the live API so results depend on your actual documents.
      Replace dataset.json questions with questions specific to your documents.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    import httpx
except ImportError:
    print("httpx not installed. Run: pip install httpx")
    sys.exit(1)

BASE_URL = "http://localhost:8000"
DATASET_PATH = Path(__file__).parent / "dataset.json"


# ── Metrics ────────────────────────────────────────────────────────────────────

def has_source_citation(answer: str) -> bool:
    """Check if answer contains [Source: ...] style citations."""
    return bool(re.search(r"\[Source:", answer, re.IGNORECASE))


def has_refusal(answer: str) -> bool:
    """Check if the answer appropriately refuses/says info not found."""
    refusal_patterns = [
        r"couldn'?t find",
        r"not found",
        r"not mentioned",
        r"not in (the|your|my)",
        r"no information",
        r"not available",
        r"don'?t have",
    ]
    return any(re.search(p, answer, re.IGNORECASE) for p in refusal_patterns)


def keyword_recall(answer: str, keywords: List[str]) -> float:
    """Fraction of expected keywords present in the answer."""
    if not keywords:
        return 1.0
    answer_lower = answer.lower()
    found = sum(1 for kw in keywords if kw.lower() in answer_lower)
    return found / len(keywords)


# ── API calls ──────────────────────────────────────────────────────────────────

def call_chat(
    client: httpx.Client,
    message: str,
    conversation_id: Optional[str] = None,
    debug: bool = True,
) -> Dict[str, Any]:
    payload = {"message": message, "debug": debug}
    if conversation_id:
        payload["conversation_id"] = conversation_id

    t0 = time.perf_counter()
    res = client.post(f"{BASE_URL}/chat", json=payload, timeout=120)
    latency = (time.perf_counter() - t0) * 1000

    res.raise_for_status()
    data = res.json()
    return {"response": data.get("data", {}), "latency_ms": latency}


def check_health(client: httpx.Client) -> Dict[str, Any]:
    res = client.get(f"{BASE_URL}/health", timeout=10)
    res.raise_for_status()
    return res.json()


# ── Evaluation runner ──────────────────────────────────────────────────────────

def evaluate(use_llm_judge: bool = False) -> None:
    dataset = json.loads(DATASET_PATH.read_text())
    questions = dataset.get("questions", [])

    print("=" * 70)
    print("  Chat-with-PDF RAG Evaluation")
    print("=" * 70)

    # Check server
    with httpx.Client() as client:
        try:
            health = check_health(client)
            print(f"\n✓ Server is up — {health.get('documents', 0)} documents, {health.get('chunks', 0)} chunks\n")
        except Exception as e:
            print(f"\n✗ Server unreachable: {e}")
            print("  Start the server first: python run.py")
            sys.exit(1)

        if health.get("documents", 0) == 0:
            print("  ⚠ No documents indexed. Upload documents before running evaluation.")
            sys.exit(1)

        results = []
        total_latency = 0.0

        for i, q_item in enumerate(questions, 1):
            qid    = q_item.get("id", f"q-{i}")
            cat    = q_item.get("category", "general")
            question = q_item.get("question", "")
            followup = q_item.get("followup")
            keywords = q_item.get("expected_keywords", [])
            notes    = q_item.get("notes", "")

            print(f"[{i}/{len(questions)}] {qid} ({cat})")
            print(f"  Q: {question}")

            conv_id = None
            try:
                # Primary question
                result = call_chat(client, question, debug=True)
                resp = result["response"]
                latency = result["latency_ms"]
                total_latency += latency

                answer   = resp.get("answer", "")
                sources  = resp.get("sources", [])
                conv_id  = resp.get("conversation_id")
                debug    = resp.get("debug_info", {})

                # Follow-up question
                followup_answer = None
                if followup:
                    fu_result = call_chat(client, followup, conversation_id=conv_id, debug=False)
                    followup_answer = fu_result["response"].get("answer", "")

                # Score
                has_sources  = len(sources) > 0
                has_citation = has_source_citation(answer)
                kw_recall    = keyword_recall(answer, keywords)
                is_absent    = (cat == "absent_answer")
                correct_refusal = is_absent and has_refusal(answer)

                record = {
                    "id": qid,
                    "category": cat,
                    "question": question,
                    "answer_length": len(answer),
                    "has_sources": has_sources,
                    "source_count": len(sources),
                    "has_citation": has_citation,
                    "keyword_recall": round(kw_recall, 3),
                    "correct_refusal": correct_refusal if is_absent else None,
                    "latency_ms": round(latency, 1),
                    "followup_ok": (followup_answer is not None) if followup else None,
                }
                results.append(record)

                # Print summary
                src_str  = f"{len(sources)} sources" if has_sources else "0 sources ⚠"
                cit_str  = "✓ cited" if has_citation else "✗ not cited"
                lat_str  = f"{latency:.0f}ms"

                if is_absent:
                    status = "✓ correctly refused" if correct_refusal else "✗ hallucinated"
                else:
                    status = cit_str

                print(f"  → {src_str} | {status} | {lat_str}")
                if followup and followup_answer:
                    print(f"  ↳ Follow-up OK (len={len(followup_answer)})")
                print()

            except Exception as exc:
                print(f"  ✗ ERROR: {exc}\n")
                results.append({"id": qid, "category": cat, "error": str(exc)})

        # ── Summary ────────────────────────────────────────────────────────────
        successful = [r for r in results if "error" not in r]
        total = len(questions)
        ok    = len(successful)

        print("=" * 70)
        print("  Summary")
        print("=" * 70)
        print(f"  Questions run:       {total}")
        print(f"  Successful:          {ok}")
        print(f"  Errors:              {total - ok}")

        if successful:
            avg_sources  = sum(r["source_count"] for r in successful) / ok
            pct_cited    = sum(1 for r in successful if r["has_citation"]) / ok * 100
            avg_latency  = sum(r["latency_ms"] for r in successful) / ok
            refusals     = [r for r in successful if r.get("correct_refusal") is not None]
            pct_refusal  = sum(1 for r in refusals if r["correct_refusal"]) / max(len(refusals), 1) * 100

            print(f"  Avg sources/answer:  {avg_sources:.1f}")
            print(f"  Citation rate:       {pct_cited:.0f}%")
            print(f"  Refusal accuracy:    {pct_refusal:.0f}% (absent-answer questions)")
            print(f"  Avg latency:         {avg_latency:.0f}ms")

        if use_llm_judge:
            print("\n  ⚠ LLM judge mode not yet implemented.")
            print("    To add: send (question, answer, expected_answer) to Gemini")
            print("    and score on a 1-5 scale for correctness + groundedness.")

        print("=" * 70)

        # Save results
        out_path = Path(__file__).parent / "results.json"
        out_path.write_text(json.dumps({"results": results}, indent=2))
        print(f"\n  Results saved to: {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run RAG evaluation")
    parser.add_argument("--llm-judge", action="store_true", help="Use LLM to score answer quality")
    args = parser.parse_args()
    evaluate(use_llm_judge=args.llm_judge)
