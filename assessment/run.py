"""Run each assessment question through the public answer function."""
import json
from pathlib import Path

from pypdf import PdfReader

from rag.ask import answer
from rag.store import PDF, ROOT

PROJECT = "Classical Philosophy & Statecraft Text Explorer"
REPO = "https://github.com/KiranSinha872/GenAiWeeklyTest01"


def matches_expectation(case, result, pages):
    if result["sources"] != case["pages"]:
        return False
    actual = result["answer"]
    if not case["pages"]:
        return actual == "[not found]"
    # The project returns one extractive answer. Check the citation independently
    # against the original page, even if all expected keywords were present.
    source = pages[case["pages"][0] - 1]
    return (bool(actual.strip()) and " ".join(actual.split()) in source
            and all(term.casefold() in actual.casefold() for term in case["terms"]))


def main():
    questions = json.loads(Path(__file__).with_name("questions.json").read_text())
    pages = [" ".join(page.extract_text().split()) for page in PdfReader(PDF).pages]
    results = []
    portal = ["Q1 — Assigned project", PROJECT, "", "Q2 — GitHub repository", REPO, ""]
    for field, case in enumerate(questions, 3):
        result = answer(case["question"])
        actual = result["answer"]
        sources = result["sources"]
        passed = matches_expectation(case, result, pages)
        results.append({"id": case["id"], "question": case["question"],
                        "expected": case["expected"], **result, "passed": passed})
        citation = " (PDF p. " + ", ".join(map(str, sources)) + ")" if sources else ""
        print(f"{case['id']}  {'PASS' if passed else 'FAIL'}\n{actual}{citation}\n", flush=True)
        portal.extend([f"Q{field} — Assessment {case['id']}", actual + citation, ""])

    count = sum(row["passed"] for row in results)
    print(f"{count}/{len(results)} assessment checks passed.")
    if count != len(results):
        print("Assessment failed. The previous submission files were preserved.")
        return False

    out = ROOT / "outputs"
    out.mkdir(exist_ok=True)
    (out / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
    (out / "portal.txt").write_text("\n".join(portal))
    return True


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
