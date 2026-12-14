"""Run each assessment question through the public answer function."""
import json
from pathlib import Path

from rag.ask import answer
from rag.store import ROOT

PROJECT = "Classical Philosophy & Statecraft Text Explorer"
REPO = "https://github.com/KiranSinha872/GenAiWeeklyTest01"


def main():
    questions = json.loads(Path(__file__).with_name("questions.json").read_text())
    results = []
    portal = ["Q1 — Assigned project", PROJECT, "", "Q2 — GitHub repository", REPO, ""]
    for field, case in enumerate(questions, 3):
        result = answer(case["question"])
        actual = result["answer"]
        sources = result["sources"]
        if case["pages"]:
            passed = all(term.casefold() in actual.casefold() for term in case["terms"])
        else:
            passed = actual == "[not found]"
        passed = passed and sources == case["pages"]
        results.append({"id": case["id"], "question": case["question"],
                        "expected": case["expected"], **result, "passed": passed})
        citation = " (PDF p. " + ", ".join(map(str, sources)) + ")" if sources else ""
        print(f"{case['id']}  {'PASS' if passed else 'FAIL'}\n{actual}{citation}\n", flush=True)
        portal.extend([f"Q{field} — Assessment {case['id']}", actual + citation, ""])

    out = ROOT / "outputs"
    out.mkdir(exist_ok=True)
    (out / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
    (out / "portal.txt").write_text("\n".join(portal))
    count = sum(row["passed"] for row in results)
    print(f"{count}/{len(results)} assessment checks passed.")
    return count == len(results)


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
