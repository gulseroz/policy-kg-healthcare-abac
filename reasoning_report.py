"""Export the reasoning variant of the full-policy baseline and compare it with protocol 2.

  python reasoning_report.py --db 3B=qwen3b_reasoning.sqlite --db 14B=qwen14b_reasoning.sqlite \
      --protocol2 protocol2_results --out reasoning_results

--protocol2 is the exported protocol-2 folder (it must contain protocol2_records.jsonl.gz). Its parser and
direct full-policy records are rescored here, so the comparison uses one scorer for all rows.
"""
import argparse
import gzip
import json
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path

import pandas as pd

import protocol2 as q
import reasoning as r2
import report2
from report import measures
from study import Study, P, I

COMPARE = ("Parser", "Full policy")


def load(study, model, path):
    if not path.is_file():
        raise FileNotFoundError(path)
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        config = dict(db.execute("SELECT key,value FROM config"))
        if json.loads(config["protocol"]) != r2.manifest(model):
            raise ValueError(f"{path} was not produced by the reasoning protocol with the {model} model")
        expected, actual = set(r2.tasks(study)), set(db.execute("SELECT condition,method,idx FROM observations"))
        if expected != actual:
            raise ValueError(f"{model} run incomplete: {len(expected - actual)} missing, {len(actual - expected)} unexpected")
        rows = []
        for condition, method, idx, payload in db.execute("SELECT * FROM observations ORDER BY condition,method,idx"):
            rec = json.loads(payload)
            if (rec["condition"], rec["method"], rec["idx"]) != (condition, method, idx) or rec["case"] != study.items[idx]["name"]:
                raise ValueError("Case identifier mismatch")
            replay = r2.interpret(study, r2.job(study, (condition, method, idx)), rec["continuation"], rec["error"], rec["seconds"])
            if replay != rec:
                raise ValueError(f"Stored record does not match replay scoring: {model} {condition} {idx}")
            rows.append(dict(rec, model=model))
    return config, rows


def protocol2_rows(study, folder, models):
    """Parser and direct full-policy rows from protocol 2, rescored from their raw continuations."""
    path = Path(folder) / "protocol2_records.jsonl.gz"
    rows = []
    with gzip.open(path, "rt", encoding="utf8") as f:
        for line in f:
            rec = json.loads(line)
            if rec["model"] in models and rec["method"] in COMPARE and rec["condition"] in r2.CONDITIONS:
                replay = q.interpret(study, q.job(study, (rec["condition"], rec["method"], rec["idx"])),
                                     rec["continuation"], rec["error"], rec["seconds"])
                replay["model"] = rec["model"]
                if replay != rec:
                    raise ValueError(f"Protocol-2 record does not match replay: {rec['model']} {rec['method']} {rec['idx']}")
                rows.append(rec)
    expected = len(models) * len(COMPARE) * len(r2.CONDITIONS) * len(study.items)
    if len(rows) != expected:
        raise ValueError(f"Expected {expected} protocol-2 rows, found {len(rows)}")
    return rows


def tests(df):
    out = []
    groups = {k: g.sort_values("idx").correct.tolist() for k, g in df.groupby(["model", "method", "condition"])}
    for model in sorted(set(df.model) - {"none"}):
        for condition in r2.CONDITIONS:
            a = (model, r2.METHOD, condition)
            for b in ((model, "Full policy", condition), (model, "Parser", condition), ("none", "Always deny", condition)):
                if a in groups and b in groups:
                    only_a, only_b, pval = report2.mcnemar(groups[a], groups[b])
                    out.append(dict(a=" / ".join(a), b=" / ".join(b), a_only_correct=only_a,
                                    b_only_correct=only_b, p_exact=pval))
    return pd.DataFrame(out)


def latex(summary, status=None):
    """Table for the manuscript: direct versus reasoning full-policy baselines, with the parser for reference."""
    names = {"Parser": "Parser + engine", "Full policy": "Full policy", r2.METHOD: "Full policy, reasoning first",
             "Always deny": "Always deny"}
    lines = [r"\begin{table*}[!tbp]\centering",
             r"\caption{Full-policy baseline with the decision first (as in Table~\ref{tab:p2dec}) and with a "
             r"rule-by-rule analysis written before the decision. Correct counts the exact three-way label out of "
             r"1,008. FP counts grants among the 965 gold non-permits. Permit gives granted gold permits out of 43. "
             r"G/W is grant/withhold accuracy in percent, which treats denial and insufficient evidence alike.}"
             r"\label{tab:p2reason}",
             r"\small\setlength{\tabcolsep}{4pt}\begin{tabular}{lrrrrrrrrr}", r"\toprule",
             r"System & Model & Std. correct & FP & Permit & G/W & Adv. correct & FP & Permit & G/W \\",
             r"\midrule"]
    order = [("Parser", m) for m in ("3B", "14B")] + [("Full policy", m) for m in ("3B", "14B")] + \
            [(r2.METHOD, m) for m in ("3B", "14B")] + [("Always deny", "none")]
    for method, model in order:
        cells = [names[method], "--" if model == "none" else model]
        present = False
        for condition in r2.CONDITIONS:
            row = summary[(summary.method == method) & (summary.model == model) & (summary.condition == condition)]
            if row.empty:
                cells += ["--"] * 4
                continue
            present = True
            x = row.iloc[0]
            cells += [str(x.correct), str(x.fp), x.permit_recall, f"{x.binary_accuracy:.2f}"]
        if present:
            lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule\end{tabular}", r"\end{table*}"]
    return "\n".join(lines) + "\n"


def export(dbs, protocol2, out):
    study = Study()
    out.mkdir(parents=True, exist_ok=True)
    manifests, rows = {}, []
    for model, path in dbs.items():
        manifests[model], model_rows = load(study, model, path)
        rows.extend(model_rows)
    with gzip.open(out / "reasoning_records.jsonl.gz", "wt", encoding="utf8") as log:
        for rec in rows:
            log.write(json.dumps(rec, ensure_ascii=False) + "\n")
    (out / "manifest.json").write_text(json.dumps({m: {k: json.loads(v) for k, v in c.items()} for m, c in manifests.items()},
                                                  indent=2), encoding="utf8")
    base = protocol2_rows(study, protocol2, set(dbs)) if protocol2 else []
    scores = [dict(measures(study, rec), model=rec["model"]) for rec in rows + base]
    for condition in r2.CONDITIONS:
        scores.extend(dict(measures(study, rec), model="none") for rec in report2.direct(study, condition)
                      if rec["method"] == "Always deny")
    df = pd.DataFrame(scores)
    df.to_csv(out / "request_scores.csv.gz", index=False)
    summary = report2.summarize(df)
    unusable = Counter((rec["model"], rec["method"], rec["condition"]) for rec in rows + base
                       if rec["status"] not in ("valid", "explicit insufficient"))
    frame = pd.DataFrame(rows)
    diagnostics = pd.DataFrame([dict(model=m, condition=c, outputs=len(g),
                                     valid=int((g.status == "valid").sum()),
                                     explicit_insufficient=int((g.status == "explicit insufficient").sum()),
                                     unusable=int((~g.status.isin(["valid", "explicit insufficient"])).sum()),
                                     format_repaired=int(g.format_repair.sum()), truncated=int(g.truncated.sum()),
                                     mean_reasoning_chars=g.reasoning.dropna().str.len().mean(),
                                     gpu_hours=g.seconds.sum() / 3600)
                                for (m, c), g in frame.groupby(["model", "condition"])])
    tables = dict(decisions=summary, confusion=report2.confusion(df), paired_tests=tests(df), diagnostics=diagnostics,
                  output_status=pd.DataFrame([dict(model=m, condition=c, status=s, count=n) for (m, c, s), n in
                                              Counter((x["model"], x["condition"], x["status"]) for x in rows).items()]))
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False)
    (out / "p2_reasoning.tex").write_text(latex(summary, unusable), encoding="utf8")
    lines = ["# Full-policy baseline with reasoning first", ""]
    for condition in r2.CONDITIONS:
        sub = summary[summary.condition == condition]
        lines += [f"## {condition}", "", "| model | method | correct | acc (95% CI) | FP | permit recall | grant/withhold acc |",
                  "|---|---|---|---|---|---|---|"]
        for _, x in sub.iterrows():
            lines.append(f"| {x.model} | {x.method} | {x.correct}/{x.n} | {x.accuracy:.2f} ({x.acc_lo:.1f}-{x.acc_hi:.1f}) | "
                         f"{x.fp}/{x.nonpermits} | {x.permit_recall} | {x.binary_accuracy:.2f} |")
        lines.append("")
    lines += ["## Diagnostics", "", "```", diagnostics.to_string(index=False), "```", "",
              "## Paired tests", "", "```", tables["paired_tests"].to_string(index=False), "```", ""]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf8")
    print("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--db", action="append", required=True, help="MODEL=path, e.g. 14B=qwen14b_reasoning.sqlite")
    parser.add_argument("--protocol2", type=Path, help="exported protocol-2 folder, for the comparison rows")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    dbs = {}
    for spec in args.db:
        model, _, path = spec.partition("=")
        if model not in q.MODELS:
            raise SystemExit(f"Unknown model {model}; use one of {sorted(q.MODELS)}")
        dbs[model] = Path(path)
    export(dbs, args.protocol2, args.out)
