"""Checks for the second-revision protocol. No model weights required: a stand-in generator
exercises the checkpoint, replay scoring and report on every scheduled task."""
import base64
import io
import json
import re
import tempfile
import unittest
import zipfile
from pathlib import Path

import protocol2 as q
import report2
from study import Study, P, D, I

ROOT = Path(__file__).parent


class FakeGenerator:
    """Returns continuations after the prefilled brace, as the real model would."""
    def __init__(self, study):
        self.study = study
        import types
        self.torch = types.SimpleNamespace(OutOfMemoryError=MemoryError,
                                           cuda=types.SimpleNamespace(empty_cache=lambda: None,
                                                                      get_device_name=lambda: "fake"),
                                           __version__="fake")

    def generate(self, batch):
        out = []
        for r in batch:
            if r["condition"] == "counterfactual":
                body = {"changes": q.policy_flip(self.study, r["request"]) or []}
            elif r["method"] == "Parser":
                body = dict(r["expected"])
                if r["condition"] == "paraphrase" and r["idx"] % 50 == 0:
                    body["resource_id"] = None
            else:
                body = dict(decision=D, explanation="x", cited_rules=[], cited_attributes=[], citations=[])
            out.append(json.dumps(body)[1:])
        return out


class Protocol2Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.study = Study()

    def test_paraphrases_keep_identifiers_and_are_unambiguous(self):
        s = self.study
        phrases = {}
        for idx, item in enumerate(s.items):
            text = q.paraphrase(s, idx)
            req = item["request"]
            self.assertIn(req["subject"]["uid"].lower(), text.lower())
            self.assertIn(req["resource"]["patient"], text)
            self.assertNotIn(req["resource"]["uid"], text)
            self.assertIsNone(re.search(r"\b(read|add an item|add a note)\b", text))
            phrase = q.resource_phrase(req["resource"], idx // 9)
            self.assertEqual(phrases.setdefault(phrase, req["resource"]["uid"]), req["resource"]["uid"])
        self.assertEqual(len({q.paraphrase(s, i) for i in range(len(s.items))}), len(s.items))

    def test_prefill_and_counterfactual_scoring(self):
        s = self.study
        row = q.job(s, ("standard", "Vanilla", 0))
        self.assertTrue(row["user"].endswith("?"))
        scored = q.interpret(s, row, '"decision": "Deny", "cited_rules": [], "cited_attributes": [], "citations": []}')
        self.assertEqual((scored["status"], scored["decision"]), ("valid", D))
        self.assertTrue(scored["raw"].startswith("{"))
        req = s.items[0]["request"]
        self.assertEqual(q.score_cf(s, req, [{"path": "environment.action", "value": "addNote"}])[0], "invalid proposal")
        flip = q.policy_flip(s, req)
        self.assertEqual(q.score_cf(s, req, flip)[:3], ("valid flip", True, len(flip)))
        self.assertEqual(q.score_cf(s, req, [])[0], "missed flip")
        hr = next(x["request"] for x in s.items if q.policy_flip(s, x["request"]) is None)
        self.assertEqual(q.score_cf(s, hr, [])[0], "correct no flip")
        cf = q.job(s, ("counterfactual", q.CF_METHOD, 0))
        self.assertNotIn("environment.action", json.loads(cf["user"])["allowed_edits"])
        self.assertNotIn("resource.type", json.loads(cf["user"])["allowed_edits"])
        self.assertEqual(len(cf["supplied_ids"]), 43)
        self.assertEqual(q.job(s, ("paraphrase", "Full policy", 5))["question"], q.paraphrase(s, 5))

    def test_statistics(self):
        self.assertEqual(report2.mcnemar([1, 1, 0, 0], [1, 0, 1, 0])[:2], (1, 1))
        self.assertAlmostEqual(report2.mcnemar([1]*10, [0]*10)[2], 2/2**10)
        lo, hi = report2.wilson(42, 43)
        self.assertTrue(lo < 97.7 < hi)

    def test_full_fake_run_and_report(self):
        s = self.study
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            original = q.Generator
            q.Generator = lambda model_key: FakeGenerator(s)
            try:
                q.run(tmp/"q3.sqlite", "3B", 16)
                q.run(tmp/"q3.sqlite", "3B", 16)  # resume: nothing scheduled
            finally:
                q.Generator = original
            with self.assertRaises(RuntimeError):
                q.database(tmp/"q3.sqlite", "14B")
            report2.export({"3B": tmp/"q3.sqlite"}, tmp/"out")
            dec = __import__("pandas").read_csv(tmp/"out/decisions.csv")
            get = lambda m, c, col: dec[(dec.method == m) & (dec.condition == c)][col].iloc[0]
            self.assertEqual(get("Parser", "standard", "correct"), 1008)
            self.assertEqual(get("Structured", "paraphrase", "correct"), 1008)
            self.assertEqual(get("Vanilla", "standard", "correct"), 715)
            self.assertEqual(get("Vanilla", "standard", "binary_correct"), 965)
            status = __import__("pandas").read_csv(tmp/"out/output_status.csv")
            missing = status[(status.condition == "paraphrase") & (status.method == "Parser") & (status.status == "missing field")]
            self.assertEqual(int(missing["count"].iloc[0]), 21)
            ext = __import__("pandas").read_csv(tmp/"out/extraction.csv")
            self.assertEqual(int(ext[ext.condition == "paraphrase"].triple.iloc[0]), 1008 - 21)
            cf = __import__("pandas").read_csv(tmp/"out/counterfactual_summary.csv")
            self.assertEqual(int(cf[cf.model == "3B"].valid.iloc[0]), 416)
            self.assertEqual(int(cf[cf.model == "3B"]["status: correct no flip"].iloc[0]), 592)
            self.assertEqual(int(cf[cf.model == "policy search"].valid.iloc[0]), 416)
            self.assertTrue((tmp/"out/summary.md").read_text().startswith("# Protocol 2"))

    def test_notebook_sources(self):
        book = json.loads((ROOT/"Colab_evaluation_v2.ipynb").read_text("utf8"))
        code = next("".join(c["source"]) for c in book["cells"] if "source_archive = " in "".join(c["source"]))
        encoded = code.split("source_archive = '")[1].split("'")[0]
        with zipfile.ZipFile(io.BytesIO(base64.b64decode(encoded))) as src:
            self.assertEqual(sorted(src.namelist()), sorted(SOURCES))
            for file in src.namelist():
                self.assertEqual(src.read(file).decode().splitlines(), (ROOT/file).read_text("utf8").splitlines())


SOURCES = ("policy.py", "study.py", "archived_prompts.py", "inference.py", "report.py", "protocol2.py", "report2.py")

if __name__ == "__main__":
    unittest.main()
