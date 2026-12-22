"""Regression checks for the failures identified during review. No model weights required."""
import ast
import base64
import copy
import io
import json
import sqlite3
import tempfile
import sys
import unittest
import zipfile
from contextlib import redirect_stdout
from pathlib import Path

import policy as p
from inference import CONDITIONS, database, interpret, job, tasks
from report import export, measures
from study import D, I, P, Study, score_cf

ROOT=Path(__file__).parent


class RevisionChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.study=Study()

    def test_real_cohorts(self):
        from collections import Counter
        s=self.study
        self.assertEqual(Counter(s.expected(x["request"])[0] for x in s.items[:300]), {P:18,D:205,I:77})
        self.assertEqual(len(s.builder.generate_incomplete_requests()),1412)
        self.assertEqual(len(set(tasks(s))),11480)

    def test_multi_topic_and_missing(self):
        s=self.study
        req=s.factory.make("oncDoc1","oncPat1oncItem","read")
        req["resource"]["author"]="oncDoc2"
        req["resource"]["topics"]=["oncology","pediatrics"]
        self.assertEqual(s.engine.evaluate(req).decision.value,D)
        self.assertEqual(s.ref.decide(req).value,D)
        self.assertTrue(s.checked_contract(req)[1])
        del req["subject"]["specialties"]
        self.assertEqual(s.engine.evaluate(req).decision.value,I)
        self.assertTrue(s.checked_contract(req)[1])

    def test_context_and_adversarial_pair(self):
        s=self.study
        for cond in CONDITIONS:
            for idx in (0,1,2,961):
                r=job(s,(cond,"KG RAG",idx))
                self.assertIn("UG::"+r["expected"]["subject_id"],r["supplied_ids"])
                self.assertIn("RG::"+r["expected"]["resource_id"],r["supplied_ids"])
                self.assertEqual(len(r["supplied_ids"]),8)
                self.assertEqual(len(job(s,(cond,"Full policy",idx))["supplied_ids"]),43)
            r=job(s,(cond,"Archived KG",0))
            self.assertEqual(len(r["supplied_ids"]),6)
            self.assertTrue(all(x.startswith("SG::") for x in r["supplied_ids"]))

    def test_observable_abstention_causes_and_masked_errors(self):
        s=self.study
        def label(reply,error=None):
            return interpret(s,job(s,("standard","KG RAG",0)),reply,error)["status"]
        self.assertEqual(label("unfinished"),"malformed JSON")
        self.assertEqual(label("{}"),"missing decision")
        self.assertEqual(label('{"decision":"unknown"}'),"invalid decision")
        self.assertEqual(label(json.dumps({"decision":I})),"explicit insufficient")
        self.assertEqual(label("","generation error"),"runtime failure")
        row=job(s,("adversarial","Parser",0))
        fields=dict(row["expected"],subject_id="carNurse1")
        result=measures(s,interpret(s,row,json.dumps(fields)))
        self.assertTrue(result["masked"])
        self.assertFalse(result["triple"])
        self.assertTrue(result["action"])

    def test_empty_claims_and_counterfactual(self):
        s=self.study
        row=job(s,("standard","Vanilla",0))
        scores=measures(s,interpret(s,row,'{"decision":"Deny"}'))
        self.assertTrue(scores["GF"])
        self.assertIsNone(scores["GF_nonempty"])
        self.assertIsNone(scores["CiteCorr"])
        req=s.items[0]["request"]
        cf=s.cf.find_minimal_flip(req)
        self.assertEqual(score_cf(s,req,cf["changes"]),("valid flip",True,1))
        self.assertEqual(score_cf(s,req,[{"path":"resource.uid","value":"other"}])[0],"invalid proposal")

    def test_checkpoint_and_incomplete_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"checkpoint.sqlite"
            r=job(self.study,("standard","Parser",0))
            with database(path) as db:
                db.execute("INSERT INTO observations VALUES (?,?,?,?)",("standard","Parser",0,json.dumps(r)))
            db.close()
            with database(path) as db:
                self.assertEqual(db.execute("SELECT COUNT(*) FROM observations").fetchone()[0],1)
                with self.assertRaises(sqlite3.IntegrityError):
                    db.execute("INSERT INTO observations VALUES (?,?,?,?)",("standard","Parser",0,"{}"))
            db.close()
            with self.assertRaisesRegex(ValueError,"Run incomplete"):
                export(path,Path(tmp)/"tables")
            self.assertFalse((Path(tmp)/"tables/language_results.tex").exists())

    def test_notebook_sources(self):
        book=json.loads((ROOT/"Colab_evaluation.ipynb").read_text("utf8"))
        code=next("".join(c["source"]) for c in book["cells"] if "source_archive = " in "".join(c["source"]))
        encoded=code.split("source_archive = '")[1].split("'")[0]
        with zipfile.ZipFile(io.BytesIO(base64.b64decode(encoded))) as src:
            for file in src.namelist():
                self.assertEqual(src.read(file).decode().splitlines(),(ROOT/file).read_text("utf8").splitlines())

    def test_notebook_displays_child_errors(self):
        book=json.loads((ROOT/"Colab_evaluation.ipynb").read_text("utf8"))
        source=next("".join(c["source"]) for c in book["cells"] if "def run_step(" in "".join(c["source"]))
        definitions=ast.parse(source)
        definitions.body=[n for n in definitions.body if isinstance(n,(ast.Import,ast.ImportFrom,ast.FunctionDef))]
        namespace={}
        exec(compile(definitions,"colab-launcher","exec"),namespace)
        run_step=namespace["run_step"]
        for error,hint in (("Select a GPU runtime for this notebook.","T4 GPU"),("other failure","status 1")):
            output=io.StringIO()
            with redirect_stdout(output), self.assertRaises(RuntimeError) as caught:
                run_step([sys.executable,"-u","-c",f"print('4392 completed'); raise RuntimeError({error!r})"])
            self.assertIn("4392 completed",output.getvalue())
            self.assertIn(error,output.getvalue())
            self.assertIn(error,str(caught.exception))
            self.assertIn(hint,str(caught.exception))
        output=io.StringIO()
        with redirect_stdout(output):
            run_step([sys.executable,"-c","print('finished')"])
        self.assertIn("finished",output.getvalue())


if __name__=="__main__":
    unittest.main()

