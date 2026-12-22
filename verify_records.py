"""Check the released model outputs without a GPU.

For every stored output in protocol2_results and reasoning_results this script
  1. rebuilds the prompt from the study definition and checks that it equals the stored prompt,
  2. rescores the stored raw continuation and checks the decision, status and counterfactual outcome,
  3. recomputes the decision table and compares it with the released decisions.csv.

  python verify_records.py
"""
import gzip
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

import protocol2 as q
import reasoning as r2
import report2
from report import measures
from study import Study

ROOT = Path(__file__).parent
CHECKED = ["correct", "fp", "permit_recall", "binary_correct"]


def records(path):
    with gzip.open(path, "rt", encoding="utf8") as stream:
        return [json.loads(line) for line in stream]


def replay(study, rows, job, interpret):
    problems = Counter()
    for rec in rows:
        row = job(study, (rec["condition"], rec["method"], rec["idx"]))
        if (row["system"], row["user"], row["prefill"]) != (rec["system"], rec["user"], rec["prefill"]):
            problems["prompt differs"] += 1
            continue
        out = interpret(study, row, rec["continuation"], rec["error"])
        fields = ["status", "cf_status", "minimal"] if rec["condition"] == "counterfactual" else ["status", "decision"]
        if any(out.get(f) != rec.get(f) for f in fields):
            problems["score differs"] += 1
    return problems


def compare(table, released, label):
    merged = table.merge(released, on=["model", "method", "condition"], suffixes=("", "_released"))
    bad = [(k, x) for _, x in merged.iterrows() for k in CHECKED if str(x[k]) != str(x[k + "_released"])]
    print(f"{label}: compared {len(merged)} rows of decisions.csv, {len(bad)} differences")
    return not bad and len(merged) == len(released)


def main():
    study = Study()
    ok = True
    p2 = records(ROOT/"protocol2_results/protocol2_records.jsonl.gz")
    rs = records(ROOT/"reasoning_results/reasoning_records.jsonl.gz")
    expected = {"protocol 2": 2*len(list(q.tasks(study))), "reasoning": 2*len(list(r2.tasks(study)))}
    for label, rows, job, interpret in (("protocol 2", p2, q.job, q.interpret),
                                         ("reasoning", rs, r2.job, r2.interpret)):
        keys = {(x["model"], x["condition"], x["method"], x["idx"]) for x in rows}
        problems = replay(study, rows, job, interpret)
        print(f"{label}: {len(rows)} outputs (expected {expected[label]}), {len(keys)} unique, "
              f"replay problems: {dict(problems) or 'none'}")
        ok &= len(rows) == len(keys) == expected[label] and not problems

    base = [dict(measures(study, x), model="none") for c in q.CONDITIONS for x in report2.direct(study, c)]
    scores = pd.DataFrame([dict(measures(study, x), model=x["model"]) for x in p2 if x["condition"] != "counterfactual"]
                          + base)
    ok &= compare(report2.summarize(scores), pd.read_csv(ROOT/"protocol2_results/decisions.csv"), "protocol 2")

    keep = [x for x in p2 if x["method"] in ("Parser", "Full policy") and x["condition"] in r2.CONDITIONS]
    base = [dict(measures(study, x), model="none") for c in r2.CONDITIONS for x in report2.direct(study, c)
            if x["method"] == "Always deny"]
    scores = pd.DataFrame([dict(measures(study, x), model=x["model"]) for x in rs + keep] + base)
    ok &= compare(report2.summarize(scores), pd.read_csv(ROOT/"reasoning_results/decisions.csv"), "reasoning")

    print("All checks passed." if ok else "CHECK FAILED.")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
