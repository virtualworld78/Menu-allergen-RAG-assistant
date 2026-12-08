"""
Evaluate the Harvest House RAG pipeline on eval/test_cases.json.

Usage (from the repo root, after `python ingest.py`):
    python eval/run_eval.py                    # retrieval + answer checks
    python eval/run_eval.py --retrieval-only   # retrieval hit rate only

Checks per case:
  retrieval: at least one expected dish id is in the top-K retrieved recipes
             (skipped when expect_dishes is empty)
  answer:    every `must` regex matches, no `must_not` regex matches (case-insensitive)
"""
import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import rag  # noqa: E402

CASES = Path(__file__).with_name("test_cases.json")
OUT = Path(__file__).with_name("results.json")


def check_answer(answer: str, case: dict) -> list[str]:
    problems = []
    for pat in case.get("must", []):
        if not re.search(pat, answer, re.I):
            problems.append(f"missing: {pat}")
    for pat in case.get("must_not", []):
        if re.search(pat, answer, re.I):
            problems.append(f"forbidden: {pat}")
    return problems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--retrieval-only", action="store_true")
    args = ap.parse_args()

    cases = json.loads(CASES.read_text())
    openai_client, _ = rag.get_clients() if not args.retrieval_only else (None, None)
    if args.retrieval_only:
        from openai import OpenAI
        import os
        openai_client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

    results, by_group = [], defaultdict(lambda: {"n": 0, "retrieval": 0, "retrieval_n": 0, "answer": 0, "answer_n": 0})
    for c in cases:
        g = by_group[c["group"]]
        g["n"] += 1
        recipes = rag.retrieve_recipes(rag.embed_query(c["q"], openai_client))
        ids = [r["id"] for r in recipes]
        r_ok = None
        if c["expect_dishes"]:
            r_ok = any(d in ids for d in c["expect_dishes"])
            g["retrieval_n"] += 1
            g["retrieval"] += int(r_ok)
        a_ok, problems, answer = None, [], None
        if not args.retrieval_only:
            answer = rag.answer_question(c["q"])["answer"]
            problems = check_answer(answer, c)
            a_ok = not problems
            g["answer_n"] += 1
            g["answer"] += int(a_ok)
        results.append({"id": c["id"], "group": c["group"], "q": c["q"], "retrieved": ids,
                        "retrieval_ok": r_ok, "answer_ok": a_ok, "problems": problems, "answer": answer})
        print(f"{c['id']:4} retrieval={r_ok!s:5} answer={a_ok!s:5} {c['q']}")

    print("\nGroup                 retrieval   answer")
    tr = tn = ta = tan = 0
    for name, g in by_group.items():
        r = f"{g['retrieval']}/{g['retrieval_n']}" if g["retrieval_n"] else "-"
        a = f"{g['answer']}/{g['answer_n']}" if g["answer_n"] else "-"
        print(f"{name:22}{r:11} {a}")
        tr += g["retrieval"]; tn += g["retrieval_n"]; ta += g["answer"]; tan += g["answer_n"]
    print(f"{'TOTAL':22}{tr}/{tn:<9} {ta}/{tan}")
    OUT.write_text(json.dumps(results, indent=2))
    print(f"\nSaved {OUT}")
    failing = [r for r in results if r["retrieval_ok"] is False or r["answer_ok"] is False]
    for r in failing:
        print(f"FAIL {r['id']}: retrieval_ok={r['retrieval_ok']} {r['problems']}")


if __name__ == "__main__":
    main()
