"""PDF download tests (tmp dirs, real fpdf2 rendering, no network).

Run: .venv\\Scripts\\python.exe -m unittest discover -s tests -v
"""
import tempfile
import unittest
from pathlib import Path

from core.pdf import _safe, clamp_limit, save_pdf


def _read_pdf(tmp, result):
    path = Path(result["pdf_path"])
    assert path.exists(), f"PDF not saved: {path}"
    return path.read_bytes()


class TestSafeAndClamp(unittest.TestCase):
    def test_safe_preserves_unicode(self):
        # Embedded TTF fonts render full Unicode; no latin-1 transliteration.
        self.assertEqual(_safe("a \u2014 b \u2605 \u2022"), "a \u2014 b \u2605 \u2022")
        self.assertEqual(_safe(None), "")
        self.assertEqual(_safe(42), "42")
        self.assertNotIn("\x00", _safe("a\x00b"))

    def test_clamp_limit(self):
        self.assertEqual(clamp_limit(10), 10)
        self.assertEqual(clamp_limit(9999), 500)
        self.assertEqual(clamp_limit(0), 1)
        self.assertEqual(clamp_limit("bad"), 100)
        self.assertEqual(clamp_limit(None), 100)


class TestSavePdf(unittest.TestCase):
    def test_commits_pdf(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = save_pdf("commits", {
                "repo": {"full_name": "pallets/flask"},
                "commits": [{"sha": "abc1234", "date": "2026-12-01",
                             "author": "dev", "message": "fix \u2014 thing"}],
                "row_count": 1, "truncated": False,
            }, downloads_dir=Path(tmp))
            data = _read_pdf(tmp, result)
            self.assertTrue(data.startswith(b"%PDF"))
            self.assertGreater(len(data), 500)
            # A real embedded font (TTF subset stream) must be present.
            self.assertIn(b"FontFile", data)
            self.assertEqual(result["row_count"], 1)
            self.assertEqual(result["kind"], "commits")
            self.assertIn("pallets-flask-commits-", Path(result["pdf_path"]).name)

    def test_all_kinds_render(self):
        samples = {
            "issues": {"repo": {"full_name": "a/b"},
                       "issues": [{"number": 1, "title": "Crash", "state": "open",
                                   "labels": ["bug"], "updated_at": "2026-01-01",
                                   "category": "bug", "severity": "high"}],
                       "category_counts": {"bug": 1}, "row_count": 1},
            "pull_requests": {"repo": {"full_name": "a/b"},
                              "pull_requests": [{"number": 2, "title": "WIP",
                                                 "state": "open", "author": "dev",
                                                 "updated_at": "2026-01-01"}],
                              "row_count": 1},
            "contributors": {"repo": {"full_name": "a/b"},
                             "contributors": [{"login": "dev", "contributions": 5}],
                             "row_count": 1},
            "overview": {"repo": {"full_name": "a/b", "description": "d", "stars": 1,
                                  "forks": 2, "open_issues": 3, "language": "Python",
                                  "license": "MIT", "archived": False,
                                  "default_branch": "main", "topics": ["web"],
                                  "created_at": "2020-01-01", "pushed_at": "2026-01-01"},
                         "languages": {"Python": 100}, "row_count": 0},
            "health": {"repo": {"full_name": "a/b", "description": "d", "stars": 1,
                                "forks": 2, "open_issues": 3},
                       "health": {"total": 80, "rating": "Healthy",
                                  "subscores": {"activity": {"score": 25, "max": 30}},
                                  "strengths": ["active"], "concerns": []},
                       "metrics": {"commits_in_window": 5}, "row_count": 0},
        }
        with tempfile.TemporaryDirectory() as tmp:
            for kind, data in samples.items():
                with self.subTest(kind=kind):
                    result = save_pdf(kind, data, downloads_dir=Path(tmp))
                    data_bytes = _read_pdf(tmp, result)
                    self.assertTrue(data_bytes.startswith(b"%PDF"), kind)

    def test_empty_data_still_produces_pdf(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = save_pdf("commits", {"repo": {"full_name": "a/b"},
                                          "commits": [], "row_count": 0},
                              downloads_dir=Path(tmp))
            self.assertTrue(_read_pdf(tmp, result).startswith(b"%PDF"))

    def test_unknown_kind_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                save_pdf("bogus", {"repo": {"full_name": "a/b"}},
                         downloads_dir=Path(tmp))


if __name__ == "__main__":
    unittest.main()
