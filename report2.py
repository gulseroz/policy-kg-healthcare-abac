"""Export and summarize protocol-2 checkpoints (one SQLite file per model).

Usage: python report2.py --db 3B=/path/qwen3b.sqlite --db 14B=/path/qwen14b.sqlite --out results2
"""
import argparse
import gzip
import json
import math
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path

import pandas as pd

import protocol2 as q
from report import measures
from study import Study, LABELS, FIELDS, P, D, I

METRICS = ("GF", "Prec_rule", "Prec_attr", "KGHallu", "Unsupported", "coverage", "CiteCorr", "CiteFaith",
           "empty", "GF_nonempty")


def wilson(k, n, z=1.959964):
    if not n:
        return float("nan"), float("nan")
    phat = k / n
    centre = (phat + z*z/(2*n)) / (1 + z*z/n)
    half = z * math.sqrt(phat*(1-phat)/n + z*z/(4*n*n)) / (1 + z*z/n)
    return 100*max(0.0, centre-half), 100*min(1.0, centre+half)


def mcnemar(a, b):
    """Exact two-sided McNemar test on paired booleans. Returns (a only, b only, p)."""
    only_a = int(sum(x and not y for x, y in zip(a, b)))
    only_b = int(sum(y and not x for x, y in zip(a, b)))
    n = only_a + only_b
    if not n:
        return only_a, only_b, 1.0
    tail = sum(math.comb(n, k) for k in range(0, min(only_a, only_b)+1)) / 2**n
    return only_a, only_b, min(1.0, 2*tail)


def load(study, model, path):
    if not path.is_file():
        raise FileNotFoundError(path)
    with closing(sqlite3.connect(path.resolve().as_uri()+"?mode=ro", uri=True)) as db:
        config = dict(db.execute("SELECT key,value FROM config"))
        if json.loads(config["protocol"]) != q.manifest(model):
            raise ValueError(f"{path} was not produced by protocol 2 with the {model} model")
        expected, actual = set(q.tasks(study)), set(db.execute("SELECT condition,method,idx FROM observations"))
        if expected != actual:
            raise ValueError(f"{model} run incomplete: {len(expected-actual)} missing, {len(actual-expected)} unexpected")
        rows = []
        for condition, method, idx, payload in db.execute("SELECT * FROM observations ORDER BY condition,method,idx"):
            r = json.loads(payload)
            if (r["condition"], r["method"], r["idx"]) != (condition, method, idx) or r["case"] != study.items[idx]["name"]:
                raise ValueError("Case identifier mismatch")
            replay = q.interpret(study, q.job(study, (condition, method, idx)), r["continuation"], r["error"], r["seconds"])
            if replay != r:
                raise ValueError(f"Stored record does not match replay scoring: {model} {condition} {method} {idx}")
            rows.append(dict(r, model=model))
    return config, rows


def direct(study, condition):
    for idx, item in enumerate(study.items):
        request = item["request"]
        gold, gr, ga = study.expected(request)
        contract, ok, attrs = study.checked_contract(request)
        assert ok
        for name, decision in (("Structured", gold), ("Always deny", D), ("Always abstain", I)):
            s = name == "Structured"
            yield dict(idx=idx, condition=condition, method=name, gold=gold, decision=decision, status="deterministic",
                       gold_rules=gr, gold_attrs=ga, cited_rules=contract["decisive_rules"] if s else [],
                       cited_attributes=attrs if s else [], citations=contract["citations"] if s else [],
                       supplied_ids=[x["id"] for x in study.rules] if s else [])


def summarize(df):
    out = []
    for (model, method, condition), g in df.groupby(["model", "method", "condition"]):
        n, k = len(g), int(g.correct.sum())
        grant = g.pred == P
        binary = (grant == (g.gold == P))
        row = dict(model=model, method=method, condition=condition, n=n, correct=k, accuracy=100*k/n)
        row["acc_lo"], row["acc_hi"] = wilson(k, n)
        row.update(fp=int(g.fp.sum()), nonpermits=int((g.gold != P).sum()),
                   fp_rate=100*g.fp.sum()/max(1, (g.gold != P).sum()),
                   binary_correct=int(binary.sum()), binary_accuracy=100*binary.mean(),
                   abstain=100*g.abstain.mean())
        row["binary_lo"], row["binary_hi"] = wilson(int(binary.sum()), n)
        for label, short in zip(LABELS, ("permit", "deny", "insufficient")):
            gold = g[g.gold == label]
            row[f"{short}_recall"] = f"{int((gold.pred == label).sum())}/{len(gold)}"
        for m in METRICS:
            valid = g[m].dropna()
            row[m] = 100*valid.astype(float).mean() if len(valid) else None
            row[m+"_n"] = len(valid)
        out.append(row)
    return pd.DataFrame(out)


def confusion(df):
    out = []
    for (model, method, condition), g in df.groupby(["model", "method", "condition"]):
        mat = pd.crosstab(g.gold, g.pred).reindex(index=LABELS, columns=LABELS, fill_value=0)
        for label in LABELS:
            out.append(dict(model=model, method=method, condition=condition, gold=label, **mat.loc[label].to_dict()))
    return pd.DataFrame(out)


def paired_tests(df):
    out = []
    key = lambda g: g.sort_values("idx").correct.tolist()
    groups = {k: g for k, g in df.groupby(["model", "method", "condition"])}
    def add(kind, a, b):
        if a in groups and b in groups:
            x, y = key(groups[a]), key(groups[b])
            only_a, only_b, pval = mcnemar(x, y)
            out.append(dict(comparison=kind, a=" / ".join(a), b=" / ".join(b), a_only_correct=only_a,
                            b_only_correct=only_b, p_exact=pval))
    models = sorted(set(df.model) - {"none"})
    for model in models:
        for condition in q.CONDITIONS:
            for method in (*q.METHODS[1:], "Always deny"):
                other = "none" if method == "Always deny" else model
                add("parser vs baseline", (model, "Parser", condition), (other, method, condition))
        for method in q.METHODS:
            add("wording", (model, method, "standard"), (model, method, "adversarial"))
            add("wording", (model, method, "standard"), (model, method, "paraphrase"))
    if len(models) == 2:
        for method in q.METHODS:
            for condition in q.CONDITIONS:
                add("model size", (models[0], method, condition), (models[1], method, condition))
    return pd.DataFrame(out)


def extraction(df, rows):
    out, failures = [], []
    parser = df[df.method == "Parser"].copy()
    for k in (*FIELDS, "triple", "masked"):
        parser[k] = parser[k].astype(bool)
    for (model, condition), g in parser.groupby(["model", "condition"]):
        out.append(dict(model=model, condition=condition, n=len(g), **{k: int(g[k].sum()) for k in (*FIELDS, "triple", "masked")},
                        wrong_and_wrong_decision=int((~g.triple & ~g.correct).sum())))
    for r in rows:
        if r["method"] == "Parser" and r["condition"] != "counterfactual":
            got = r["extracted"] or {}
            bad = [k for k in FIELDS if got.get(k) != r["expected"][k]]
            if bad or r["status"] != "valid":
                failures.append(dict(model=r["model"], condition=r["condition"], idx=r["idx"], question=r["question"],
                                     status=r["status"], wrong_fields=",".join(bad),
                                     expected=json.dumps(r["expected"]), extracted=json.dumps(got),
                                     gold=r["gold"], decision=r["decision"]))
    return pd.DataFrame(out), pd.DataFrame(failures)


def counterfactuals(study, rows):
    detail, summary = [], []
    policy = [q.policy_flip(study, item["request"]) for item in study.items]
    summary.append(dict(model="policy search", attempts=len(policy), valid=sum(f is not None for f in policy),
                        one_edit=sum(len(f) == 1 for f in policy if f), two_edit=sum(len(f) == 2 for f in policy if f)))
    for model in sorted({r["model"] for r in rows}):
        cf = [r for r in rows if r["model"] == model and r["condition"] == "counterfactual"]
        status = Counter(r["cf_status"] for r in cf)
        valid = [r for r in cf if r["cf_status"] == "valid flip"]
        flippable = [r for r, f in zip(sorted(cf, key=lambda r: r["idx"]), policy) if f is not None]
        access = [r for r in valid if (r["gold"] == P) != (r["new_decision"] == P)]
        paths = Counter(c["path"] for r in valid for c in r["changes"])
        summary.append(dict(model=model, attempts=len(cf), valid=len(valid), minimal=sum(r["minimal"] for r in valid),
                            mean_size=sum(r["size"] for r in valid)/len(valid) if valid else None,
                            grant_changing=len(access), flippable=len(flippable),
                            flippable_solved=sum(r["cf_status"] == "valid flip" for r in flippable),
                            **{"status: "+k: v for k, v in status.items()},
                            paths=json.dumps(dict(paths.most_common()))))
        for r in cf:
            detail.append(dict(model=model, idx=r["idx"], case=r["case"], gold=r["gold"], status=r["cf_status"],
                               minimal=r["minimal"], size=r["size"], new_decision=r["new_decision"],
                               changes=json.dumps(r["changes"]), raw=r["raw"]))
    return pd.DataFrame(summary), pd.DataFrame(detail)


def export(dbs, out):
    study = Study()
    out.mkdir(parents=True, exist_ok=True)
    manifests, rows = {}, []
    for model, path in dbs.items():
        manifests[model], model_rows = load(study, model, path)
        rows.extend(model_rows)
    with gzip.open(out/"protocol2_records.jsonl.gz", "wt", encoding="utf8") as log:
        for r in rows:
            log.write(json.dumps(r, ensure_ascii=False)+"\n")
    (out/"manifest.json").write_text(json.dumps({m: {k: json.loads(v) for k, v in c.items()} for m, c in manifests.items()},
                                                indent=2), encoding="utf8")
    scores = [dict(measures(study, r), model=r["model"]) for r in rows if r["condition"] != "counterfactual"]
    for condition in q.CONDITIONS:
        scores.extend(dict(measures(study, r), model="none") for r in direct(study, condition))
    df = pd.DataFrame(scores)
    df.to_csv(out/"request_scores.csv.gz", index=False)
    summary = summarize(df)
    tables = dict(decisions=summary, confusion=confusion(df), paired_tests=paired_tests(df))
    tables["extraction"], tables["extraction_failures"] = extraction(df, rows)
    tables["counterfactual_summary"], tables["counterfactual_detail"] = counterfactuals(study, rows)
    tables["output_status"] = pd.DataFrame([dict(model=m, method=me, condition=c, status=s, count=n) for (m, me, c, s), n in
                                            Counter((r["model"], r["method"], r["condition"], r["status"]) for r in rows).items()])
    tables["runtime"] = pd.DataFrame([dict(model=m, method=me, condition=c, outputs=len(g), gpu_hours=g.seconds.sum()/3600)
                                      for (m, me, c), g in pd.DataFrame(rows).groupby(["model", "method", "condition"])])
    for name, frame in tables.items():
        frame.to_csv(out/f"{name}.csv", index=False)
    lines = ["# Protocol 2 summary", ""]
    for condition in q.CONDITIONS:
        sub = summary[summary.condition == condition]
        lines += [f"## {condition}", "", "| model | method | correct | acc (95% CI) | FP | permit recall | grant/withhold acc |",
                  "|---|---|---|---|---|---|---|"]
        for _, r in sub.iterrows():
            lines.append(f"| {r.model} | {r.method} | {r.correct}/{r.n} | {r.accuracy:.2f} ({r.acc_lo:.1f}-{r.acc_hi:.1f}) | "
                         f"{r.fp}/{r.nonpermits} | {r.permit_recall} | {r.binary_accuracy:.2f} |")
        lines.append("")
    lines += ["## Counterfactuals", "", "```", tables["counterfactual_summary"].to_string(index=False), "```", "",
              "## Extraction", "", "```", tables["extraction"].to_string(index=False), "```", ""]
    (out/"summary.md").write_text("\n".join(lines), encoding="utf8")
    print("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", action="append", required=True, help="MODEL=path, e.g. 14B=qwen14b.sqlite")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    dbs = {}
    for spec in args.db:
        model, _, path = spec.partition("=")
        if model not in q.MODELS:
            raise SystemExit(f"Unknown model {model}; use one of {sorted(q.MODELS)}")
        dbs[model] = Path(path)
    export(dbs, args.out)
