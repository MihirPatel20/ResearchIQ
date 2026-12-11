"""Integration checks for selective runs, offline rescoring and human review."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from eval.demo import demo_ask
from eval.report import build_report
from eval.run_eval import grade, HERE, read


class MergedFeatures(unittest.TestCase):
    def test_selective_run_and_rescore(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "run.json"
            cmd = [sys.executable, "-m", "eval.run_eval", "--demo", "--out", str(out)]
            subprocess.run(cmd + ["--check"], check=True, capture_output=True)
            self.assertFalse(out.exists())
            subprocess.run(cmd + ["--only", "q01"], check=True, capture_output=True)
            run = read(out)
            self.assertEqual(len(run["rows"]), 20)
            self.assertEqual(run["summary"]["pending"], 19)
            run["rows"][0]["manual_score"] = 4
            out.write_text(json.dumps(run))
            subprocess.run(cmd + ["--only", "q02"], check=True, capture_output=True)
            subprocess.run(cmd + ["--rescore"], check=True, capture_output=True)
            run = read(out)
            self.assertEqual(run["rows"][0]["manual_score"], 4)
            self.assertEqual(run["summary"]["responses_scored"], 2)
            report = out.with_name("run_summary.md").read_text(encoding="utf-8")
            self.assertEqual(report.count("**Platform answer**"), 20)
            self.assertIn(run["rows"][0]["response"]["answer"], report)

    def test_cached_judge_and_triage(self):
        item = read(HERE / "demo_set.json")[0]
        resp = demo_ask(item["question"])
        resp["citations"][0]["chunk_id"] = "wrong"
        row = {"item": item, "response": resp, "manual_score": 4}
        run = {"mode": "live", "rows": [row]}
        grade(run, lambda *_: 5)
        grade(run)
        build_report(run)
        self.assertEqual(row["scores"]["valid_citations"], 0)
        self.assertEqual(run["summary"]["judge_agreement"]["within_one"], 1)
        self.assertTrue(row["triage"])
        grade(run, lambda *_: 3, rejudge=True)
        self.assertEqual(row["scores"]["groundedness"], 3)
