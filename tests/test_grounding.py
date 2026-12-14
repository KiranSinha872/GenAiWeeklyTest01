"""Regression checks for citations, rare terms and missing details."""
import unittest

from assessment.run import matches_expectation
from rag.ask import answer


class AssessmentChecks(unittest.TestCase):
    def test_fabricated_claim_with_expected_terms_and_page_fails(self):
        case = {"pages": [1], "terms": ["treasury"]}
        result = {"sources": [1], "answer": "The treasury stores ten coins."}
        self.assertFalse(matches_expectation(case, result, ["The treasury stores gold."]))

    def test_missing_answer_requires_exact_text_and_empty_sources(self):
        case = {"pages": [], "terms": []}
        for text, sources in [("[not found].", []), ("[not found]", [1])]:
            with self.subTest(text=text, sources=sources):
                self.assertFalse(matches_expectation(case, {"answer": text, "sources": sources}, []))


class LocalRagChecks(unittest.TestCase):
    def test_short_questions_retrieve_grounded_answers(self):
        for question, page, phrase in [
            ("What is Kosha?", 8, "Royal Treasury"),
            ("What is a Parimitarthah?", 19, "Envoy Extraordinary"),
            ("Which animal draws its head and limbs into its shell?", 36, "tortoise"),
        ]:
            with self.subTest(question=question):
                result = answer(question)
                self.assertEqual(result["sources"], [page])
                self.assertIn(phrase, result["answer"])

    def test_related_passage_without_requested_salary(self):
        self.assertEqual(answer("What salary in rupees does a Shasanaharah receive?"),
                         {"answer": "[not found]", "sources": []})
