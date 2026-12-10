import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from eval.demo import A, B, demo_ask
from eval.run_eval import collect, grade, read, validate, HERE
from eval.scoring import score
from src import catalogue


class PersonFiveTests(unittest.TestCase):
    def test_batch_curation_is_all_or_nothing(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            with patch.multiple(catalogue, ROOT=root, CATALOGUE_PATH=root / "catalogue.json"):
                rows = []
                for i in range(8):
                    pdf = root / f"study{i}.pdf"
                    pdf.write_bytes(b"%PDF-1.4\nheader fixture only")
                    rows.append(dict(source_site=["Site A", "Site B"][i % 2],
                        original_research=True, has_visuals=True,
                        record=dict(paper_id=f"paper{i+1}", title=f"Study {i}", authors="Author",
                                    year=2025, license="fixture", file_path=pdf.name,
                                    source_url=f"https://example.org/study/{i}")))
                manifest = root / "manifest.json"
                manifest.write_text(json.dumps(dict(topic="test", papers=rows)))
                self.assertEqual(catalogue.curate(manifest), 8)
                self.assertEqual(catalogue.get("paper1").title, "Study 0")
                self.assertEqual(catalogue.next_paper_id(), "paper9")
                rows[1]["record"]["paper_id"] = "paper1"
                manifest.write_text(json.dumps(dict(topic="test", papers=rows)))
                with self.assertRaises(ValueError):
                    catalogue.curate(manifest)
                self.assertEqual(len(catalogue.load()), 8)

    def test_fractional_recall_and_dropped_citation(self):
        q = read(HERE / "demo_set.json")[5]
        r = demo_ask(q["question"])
        r.update(sources=[A], dropped_citations=["S9"])
        s = score(q, r)
        self.assertEqual(s["recall"], 0.5)
        self.assertEqual((s["valid_citations"], s["attempted_citations"]), (1, 3))

    def test_compare_uses_beyond_rank_five(self):
        q = read(HERE / "demo_set.json")[5]
        r = demo_ask(q["question"])
        r["sources"] = [dict(A, paper_id="other")] * 5 + [A, B]
        s = score(q, r)
        self.assertEqual((s["recall"], s["reciprocal_rank"]), (1, 1/6))

    def test_failed_call_can_be_audited(self):
        items = read(HERE / "demo_set.json")
        validate(items)
        def offline(question):
            raise ConnectionError("test")
        with TemporaryDirectory() as folder:
            out = Path(folder) / "results.json"
            collect(items[:1], offline, out, "test")
            run = read(out)
            grade(run)
            self.assertEqual(run["rows"][0]["pipeline_error"], "ConnectionError")
            self.assertEqual(run["summary"]["responses_scored"], 0)
