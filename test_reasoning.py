"""Checks for the reasoning variant of the full-policy baseline. A stand-in generator exercises the
checkpoint, the format repair, replay scoring and the comparison report; no model weights are needed."""
import base64
import io
import json
import tempfile
import types
import unittest
import zipfile
from pathlib import Path

import protocol2 as q
import reasoning as r2
import reasoning_report
from study import Study, P, D, I

ROOT = Path(__file__).parent
PROTOCOL2 = ROOT / "protocol2_results"


class FakeGenerator:
    """Continues after the prefilled '{"reasoning": "', as the real model would."""
    def __init__(self, model_key):
        self.torch = types.SimpleNamespace(OutOfMemoryError=MemoryError, __version__="fake",
                                           cuda=types.SimpleNamespace(empty_cache=lambda: None,
                                                                      get_device_name=lambda: "fake"))

    def generate(self, batch):
        out = []
        for r in batch:
            tail = json.dumps(dict(decision=r["gold"], explanation="x", cited_rules=r["gold_rules"],
                                   cited_attributes=[], citations=[]))[1:]
            if r["idx"] % 97 == 0:          # unescaped quote inside the reasoning: needs the format repair
                out.append('R1 needs "nurse" here.", ' + tail)
            elif r["idx"] % 101 == 0:       # ran out of tokens before the decision
                out.append("R1 P1 true, R1 P2 true, R1 P3")
            else:
                out.append('R1 P1 true; R1 succeeds.", ' + tail)
        return out


class ReasoningChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.study = Study()

    def test_prompt_matches_full_policy_except_instructions(self):
        s = self.study
        for condition in r2.CONDITIONS:
            for idx in (0, 500, 1007):
                a, b = q.job(s, (condition, "Full policy", idx)), r2.job(s, (condition, r2.METHOD, idx))
                self.assertEqual(a["user"], b["user"])
                self.assertEqual(a["question"], b["question"])
                self.assertEqual(a["supplied_ids"], b["supplied_ids"])
                self.assertTrue(b["system"].startswith(a["system"].split(" Return a JSON")[0]))
                self.assertEqual(b["prefill"], '{"reasoning": "')

    def test_repair_never_invents_a_label(self):
        s = self.study
        row = r2.job(s, ("standard", r2.METHOD, 3))
        out = r2.interpret(s, dict(row), 'checks "R1" fails.", "decision": "Deny", "explanation": "x", '
                                         '"cited_rules": [], "cited_attributes": [], "citations": []}')
        self.assertTrue(out["format_repair"])
        self.assertEqual(out["decision"], D)
        out = r2.interpret(s, dict(row), "R1 fails so the answer is Permit")
        self.assertFalse(out["format_repair"])
        self.assertTrue(out["truncated"])
        self.assertEqual((out["status"], out["decision"]), ("malformed JSON", I))

    @unittest.skipUnless((PROTOCOL2 / "protocol2_records.jsonl.gz").is_file(), "protocol-2 results not present")
    def test_full_fake_run_and_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            dbs = {}
            for model in ("3B", "14B"):
                dbs[model] = tmp / f"{model}.sqlite"
                r2.run(dbs[model], model, 16, generator_class=FakeGenerator)
                r2.run(dbs[model], model, 16, generator_class=FakeGenerator)  # resumes with nothing to do
            with self.assertRaises(RuntimeError):
                r2.database(dbs["3B"], "14B")
            reasoning_report.export(dbs, PROTOCOL2, tmp / "out")
            out = tmp / "out"
            dec = __import__("pandas").read_csv(out / "decisions.csv")
            fake = dec[dec.method == r2.METHOD]
            self.assertEqual(len(fake), 4)
            truncated = sum(1 for i in range(1008) if i % 101 == 0 and i % 97 != 0)
            gold = [self.study.expected(item["request"])[0] for item in self.study.items]
            expected = sum(1 for i in range(1008) if not (i % 101 == 0 and i % 97 != 0) or gold[i] == I)
            self.assertTrue((fake.correct == expected).all())
            fp2 = dec[(dec.method == "Full policy") & (dec.model == "14B") & (dec.condition == "standard")].iloc[0]
            self.assertEqual(fp2.correct, 254)   # protocol-2 numbers are reproduced by the comparison rows
            diag = __import__("pandas").read_csv(out / "diagnostics.csv")
            self.assertTrue((diag.format_repaired == sum(1 for i in range(1008) if i % 97 == 0)).all())
            self.assertTrue((diag.truncated == truncated).all())
            tex = (out / "p2_reasoning.tex").read_text()
            self.assertIn(r"\label{tab:p2reason}", tex)
            self.assertIn("Full policy, reasoning first", tex)

    def test_notebook_embeds_current_sources(self):
        book = json.loads((ROOT / "Colab_reasoning.ipynb").read_text("utf8"))
        cell = next("".join(c["source"]) for c in book["cells"] if "source_archive = " in "".join(c["source"]))
        encoded = cell.split("source_archive = '")[1].split("'")[0]
        with zipfile.ZipFile(io.BytesIO(base64.b64decode(encoded))) as archive:
            for name in archive.namelist():
                self.assertEqual(archive.read(name).decode("utf8"), (ROOT / name).read_text("utf8"), name)


if __name__ == "__main__":
    unittest.main()
