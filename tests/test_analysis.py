"""Analysis module tests (no LLM / no internet; model_call is injected).

Run: .venv\\Scripts\\python.exe -m unittest discover -s tests -v
"""
import json
import unittest

from core.analysis import (
    analyze_issues,
    build_categorization_prompt,
    categorize_issues,
    find_duplicates,
    heuristic_categorize,
    parse_categorization,
    similarity,
)


def issue(number, title, body="", labels=None):
    return {"number": number, "title": title, "body": body,
            "labels": labels or [], "url": f"u{number}"}


class TestHeuristic(unittest.TestCase):
    def test_bug_label_wins(self):
        r = heuristic_categorize(issue(1, "anything", labels=["bug"]))
        self.assertEqual(r["category"], "bug")
        self.assertEqual(r["confidence"], 0.9)

    def test_bug_keywords_and_severity(self):
        r = heuristic_categorize(issue(1, "App crash on startup with exception"))
        self.assertEqual(r["category"], "bug")
        self.assertEqual(r["severity"], "critical")  # 'crash on startup'

    def test_feature_and_question_keywords(self):
        self.assertEqual(heuristic_categorize(issue(1, "Feature request: add support for X"))["category"], "feature")
        self.assertEqual(heuristic_categorize(issue(2, "How to configure logging?"))["category"], "question")

    def test_unknown_is_other_low(self):
        r = heuristic_categorize(issue(1, "Miscellaneous cleanup"))
        self.assertEqual(r["category"], "other")
        self.assertEqual(r["severity"], "low")


class TestDuplicates(unittest.TestCase):
    def test_near_duplicate_detected(self):
        issues = [
            issue(1, "Crash on startup when config missing", "app fails to start"),
            issue(2, "Crash on startup when config is missing", "app fails to start"),
            issue(3, "Add dark mode theme support", "feature please"),
        ]
        pairs = find_duplicates(issues, threshold=0.6)
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0]["numbers"], [1, 2])
        self.assertGreaterEqual(pairs[0]["similarity"], 0.6)

    def test_identical_titles_similarity_high(self):
        self.assertGreater(similarity(issue(1, "Same title"), issue(2, "Same title")), 0.9)

    def test_no_issues_no_pairs(self):
        self.assertEqual(find_duplicates([]), [])


class TestCategorize(unittest.TestCase):
    def setUp(self):
        self.issues = [issue(1, "Crash bug"), issue(2, "Add export")]

    def test_valid_llm_json_used(self):
        raw = json.dumps([
            {"number": 1, "category": "bug", "severity": "high", "confidence": 0.8, "rationale": "crash"},
            {"number": 2, "category": "feature", "severity": "low", "confidence": 0.7, "rationale": "new capability"},
        ])
        out = categorize_issues(self.issues, model_call=lambda prompt: raw)
        self.assertEqual([o["category"] for o in out], ["bug", "feature"])
        self.assertEqual(out[0]["severity"], "high")

    def test_malformed_json_falls_back(self):
        out = categorize_issues(self.issues, model_call=lambda prompt: "not json at all")
        self.assertEqual(len(out), 2)
        self.assertTrue(all(o["category"] for o in out))

    def test_model_exception_falls_back(self):
        def boom(prompt):
            raise RuntimeError("llm down")
        out = categorize_issues(self.issues, model_call=boom)
        self.assertEqual(len(out), 2)

    def test_invalid_values_coerced_and_missing_filled(self):
        raw = json.dumps([{"number": 1, "category": "nonsense", "severity": "extreme",
                           "confidence": 5, "rationale": "x"}])
        out = parse_categorization(raw, self.issues)
        self.assertEqual(len(out), 2)  # issue 2 filled by heuristic
        self.assertIn(out[0]["category"], ("bug", "feature", "question", "documentation", "performance", "other"))
        self.assertLessEqual(out[0]["confidence"], 1.0)

    def test_code_fenced_json_parsed(self):
        raw = "```json\n" + json.dumps([{"number": 1, "category": "bug", "severity": "low",
                                          "confidence": 0.5, "rationale": "r"},
                                         {"number": 2, "category": "feature", "severity": "low",
                                          "confidence": 0.5, "rationale": "r"}]) + "\n```"
        out = parse_categorization(raw, self.issues)
        self.assertEqual(out[1]["category"], "feature")

    def test_analyze_issues_shape(self):
        result = analyze_issues(self.issues, model_call=lambda prompt: "bad")
        self.assertEqual(result["count"], 2)
        self.assertEqual(sum(result["category_counts"].values()), 2)
        self.assertIn("duplicate_candidates", result)

    def test_categorization_prompt_caps_body_excerpt(self):
        prompt = build_categorization_prompt([issue(1, "t", body="b" * 5000)])
        self.assertNotIn("b" * 401, prompt)

    def test_empty(self):
        self.assertEqual(categorize_issues([], model_call=lambda p: "[]"), [])


if __name__ == "__main__":
    unittest.main()
