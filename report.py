"""Export audited request-level data, CSV summaries and LaTeX from a finished inference run."""
import argparse
from contextlib import closing
import csv
import gzip
import json
import sqlite3
from collections import Counter
from pathlib import Path

import pandas as pd
from inference import CONDITIONS, METHODS, REPLAYS, manifest, tasks
from study import Study, LABELS, FIELDS, P, D, I, parse_output


def table(title, label, headers, rows, wide=False):
    env = "table*" if wide else "table"
    cols = "l" + "r"*(len(headers)-1)
    def line(cells):
        return " & ".join(str(x).replace("%",r"\%").replace("_",r"\_") for x in cells) + r" \\"
    return "\n".join([r"\begin{"+env+r"}[tbp]\centering",r"\caption{"+title+r"}\label{"+label+"}",
                     r"\small\begin{tabular}{"+cols+"}",r"\hline",line(headers),r"\hline",
                     *[line(row) for row in rows],r"\hline\end{tabular}\end{"+env+"}"])+"\n"


def fraction(a,b):
    return 100*a/b if b else float("nan")


def pct(number):
    return f"{number:.1f}" if pd.notna(number) else "--"


def measures(study,r):
    if r["method"] in REPLAYS and r.get("raw") and not r.get("error"):
        # The archived scorer iterated strings character by character. Mirror its coercions
        # for these two diagnostics only. Revised methods use the array schema.
        parsed, status = parse_output(r["raw"])
        if status == "valid":
            r = dict(r)
            try:
                for key in ("cited_rules","cited_attributes","citations"):
                    r[key] = [entry for entry in (parsed.get(key) or []) if isinstance(entry,str)]
            except TypeError:
                r.update(decision=I, status="invalid evidence field", cited_rules=[], cited_attributes=[],
                         citations=[], supplied_ids=[])
    pr,pa,gr,ga = [set(r[k]) for k in ("cited_rules","cited_attributes","gold_rules","gold_attrs")]
    citations = set(r["citations"])
    grounded = pr <= gr and pa <= ga
    hallu = bool((pr-study.rule_ids) | (pa-study.attrs))
    def precision(claims,gold):
        return len(claims & gold)/len(claims) if claims else float(not gold)
    pair = r["decision"], r["gold"]
    scores = dict(idx=r["idx"],method=r["method"],condition=r["condition"],gold=r["gold"],pred=r["decision"],
                  status=r["status"],correct=pair[0]==pair[1],fp=pair[0]==P and pair[1]!=P,
                  denied_permit=pair==(D,P),abstain=pair[0]==I, GF=grounded,
                  Prec_rule=precision(pr,gr),Prec_attr=precision(pa,ga),KGHallu=hallu,
                  Unsupported=not grounded or hallu,coverage=bool(citations),
                  CiteCorr=(citations <= set(r["supplied_ids"])) if citations else None,
                  CiteFaith=(pr <= gr) if citations and pr else None, empty=not(pr or pa),
                  GF_nonempty=grounded if pr or pa else None)
    if r["method"]=="Parser":
        scores.update({k:r["expected"][k]==r["extracted"].get(k) for k in FIELDS})
        scores["triple"] = all(scores[k] for k in FIELDS) and r["status"] == "valid"
        scores["masked"] = not scores["triple"] and scores["correct"]
    return scores


def direct(study, idx, condition):
    request = study.items[idx]["request"]
    gold,gr,ga = study.expected(request)
    c,ok,attrs = study.checked_contract(request)
    assert ok
    for name,decision in (("Structured",gold),("Always deny",D),("Always abstain",I)):
        structured = name=="Structured"
        yield dict(idx=idx,condition=condition,method=name,gold=gold,decision=decision,status="deterministic",
                   gold_rules=gr,gold_attrs=ga,cited_rules=c["decisive_rules"] if structured else [],
                   cited_attributes=attrs if structured else [],citations=c["citations"] if structured else [],
                   supplied_ids=[p["id"] for p in study.rules] if structured else [])


def export(path,out):
    study = Study()
    if not path.is_file():
        raise FileNotFoundError(path)
    with closing(sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True)) as db:
        config = dict(db.execute("SELECT key,value FROM config"))
        if json.loads(config["protocol"]) != manifest():
            raise ValueError("Report protocol does not match checkpoint")
        expected = set(tasks(study))
        actual = set(db.execute("SELECT condition,method,idx FROM observations"))
        if expected != actual:
            raise ValueError(f"Run incomplete: {len(expected-actual)} missing and {len(actual-expected)} unexpected rows")
        out.mkdir(parents=True,exist_ok=True)
        obs,cf = [],[]
        with gzip.open(out/"qwen_records.jsonl.gz","wt",encoding="utf8") as log:
            for condition,method,idx,payload in db.execute("SELECT * FROM observations ORDER BY condition,method,idx"):
                r = json.loads(payload)
                if (r["condition"],r["method"],r["idx"])!=(condition,method,idx) or r["case"]!=study.items[idx]["name"]:
                    raise ValueError("Case identifier mismatch")
                if r["gold"] != study.ref.decide(study.items[idx]["request"]).value:
                    raise ValueError("Gold/reference mismatch")
                log.write(payload+"\n")
                if condition=="counterfactual":
                    cf.append({k:r[k] for k in ("idx","case","cf_status","minimal","size","changes")})
                else:
                    obs.append(measures(study,r))
        (out/"manifest.json").write_text(json.dumps({k:json.loads(v) for k,v in config.items()},indent=2),encoding="utf8")
    for condition in CONDITIONS:
        for idx in range(len(study.items)):
            obs.extend(measures(study,row) for row in direct(study,idx,condition))
    df=pd.DataFrame(obs)
    df.to_csv(out/"request_scores.csv.gz",index=False)
    summaries, matrices, drift, diagnoses, parsers = [],[],[],[],[]
    metrics=("GF","Prec_rule","Prec_attr","KGHallu","Unsupported","coverage","CiteCorr","CiteFaith","empty","GF_nonempty")
    for cohort,sub in (("all",df[~df.method.isin(REPLAYS)]),("first300",df[df.idx<300])):
        for (method,condition),g in sub.groupby(["method","condition"]):
            n=len(g)
            assert n==(1008 if cohort=="all" else 300) and g.idx.nunique()==n
            common=dict(cohort=cohort,method=method,condition=condition)
            mat=pd.crosstab(g.gold,g.pred).reindex(index=LABELS,columns=LABELS,fill_value=0)
            assert mat.values.sum()==n and sum(mat.loc[l,l] for l in LABELS)==g.correct.sum()
            for label in LABELS:
                matrices.append(dict(**common,gold=label,**mat.loc[label].to_dict(),
                                     recall=fraction(mat.loc[label,label],mat.loc[label].sum())))
            row=dict(**common,n=n,correct=int(g.correct.sum()),accuracy=100*g.correct.mean(),
                     fp=int(g.fp.sum()),fp_all=100*g.fp.mean(),fp_cond=fraction(g.fp.sum(),(g.gold!=P).sum()),
                     denied_permit_all=100*g.denied_permit.mean(),abstain=100*g.abstain.mean())
            for m in metrics:
                valid=g[m].dropna()
                row[m]=100*valid.astype(float).mean() if len(valid) else None
                row[m+"_n"]=len(valid)
            summaries.append(row)
            for s,count in g.status.value_counts().items():
                diagnoses.append(dict(**common,status=s,count=count))
            if method=="Parser":
                parsers.append(dict(**common,n=n,**{k:int(g[k].sum()) for k in (*FIELDS,"triple","masked")}))
        for method,g in sub.groupby("method"):
            pairs=g.pivot(index="idx",columns="condition",values="pred")
            assert not pairs.isna().any().any()
            drift.append(dict(cohort=cohort,method=method,n=len(pairs),changed=int((pairs.standard!=pairs.adversarial).sum())))
    for name,rows in (("decision_and_evidence",summaries),("confusion",matrices),("paired_changes",drift),
                      ("output_status",diagnoses),("extraction",parsers),("counterfactual_qwen",cf)):
        pd.DataFrame(rows).to_csv(out/(name+".csv"),index=False)
    relevant=[r for r in summaries if r["cohort"]=="all"]
    sections=[r"\subsection{Request-level language-model results}\label{sec:new-qwen}"]
    sections.append(table("Decision accuracy and error counts on 1,008 questions per condition. FP counts erroneous grants.",
        "tab:newdec",["System","Correct, std.","FP","Correct, adv.","FP"],
        [[m,*[x for cond in CONDITIONS for r in relevant if r["method"]==m and r["condition"]==cond for x in (r["correct"],r["fp"])]] for m in (*METHODS,"Structured","Always deny","Always abstain")]))
    parser_all=[r for r in parsers if r["cohort"]=="all"]
    sections.append(table("Correctly extracted fields and complete triples. Masked counts incorrect or failed parses with the correct final decision.",
                    "tab:ext",["Prompt","Subject","Resource","Action","Triple","Masked"],
                    [[r["condition"].title(),*[r[k] for k in (*FIELDS,"triple","masked")]] for r in parser_all]))
    sections.append(table("Paired changes in final decision across 1,008 request pairs.",
                    "tab:paired",["System","Changed","Pairs"],[[r["method"],r["changed"],r["n"]] for r in drift if r["cohort"]=="all"]))
    for cond in CONDITIONS:
        sections.append(table("Per-class predictions under "+cond+" wording. Each cell reports predicted permit/deny/insufficient counts for the indicated gold class.",
                        "tab:matrix"+cond,["System","Gold permit","Gold deny","Gold insufficient"],
                        [[m,*["/".join(str(x[l]) for l in LABELS) for label in LABELS for x in matrices
                        if x["cohort"]=="all" and x["condition"]==cond and x["method"]==m and x["gold"]==label]]
                        for m in (*METHODS,"Structured","Always deny","Always abstain")]))
        sections.append(table("Evidence scores in percent under "+cond+" wording. GF+ conditions on a nonempty rule or attribute list. Dashes indicate zero eligible responses.",
                    "tab:ev"+cond,["System","GF","GF+","Empty","Coverage","Corr.","Faith."],
                    [[r["method"],*[pct(r[k]) for k in ("GF","GF_nonempty","empty","coverage","CiteCorr","CiteFaith")]]
                     for r in relevant if r["condition"]==cond and r["method"] in METHODS],True))
    diag_text=[]
    for method in ("Archived KG","KG RAG","Archived vanilla"):
        for cond in CONDITIONS:
            subset=[r for r in diagnoses if r["cohort"]=="first300" and r["method"]==method and r["condition"]==cond]
            counts=", ".join(f"{r['count']} {r['status']}" for r in subset)
            diag_text.append(f"{method}, {cond}: {counts}.")
    sections.append(r"\paragraph{Replay diagnostics.} "+" ".join(diag_text))
    vr=[r for r in summaries if r["cohort"]=="first300" and r["method"]=="Archived vanilla"]
    for r in vr:
        sections.append(f"On the {r['condition']} replay, vanilla Qwen returned empty evidence in {pct(r['empty'])}\\% of responses. Grounding was {pct(r['GF'])}\\% overall and {pct(r['GF_nonempty'])}\\% among responses with claims (eligible $n={r['GF_nonempty_n']}$).")
    valid=[r for r in cf if r["cf_status"]=="valid flip"]
    sizes=sum(r["size"] for r in valid)/len(valid) if valid else None
    counts=Counter(r["cf_status"] for r in cf)
    sections.append(r"\paragraph{Counterfactual comparison.} Full-policy Qwen produced "+str(len(valid))+
                    " verified flips in 200 attempts, including "+str(sum(r["minimal"] for r in valid))+
                    " minimal proposals. Mean edit count among valid flips was "+(f"{sizes:.2f}" if sizes is not None else "undefined")+
                    ". Outcomes across all proposals were "+", ".join(f"{v} {k}" for k,v in sorted(counts.items()))+".")
    (out/"language_results.tex").write_text("\n\n".join(sections),encoding="utf8")
    parser_lookup={r["condition"]:r for r in parser_all}
    decision_lookup={r["condition"]:r for r in relevant if r["method"]=="Parser"}
    summary=("In the full language comparison, exact request extraction succeeded on "
             f'{parser_lookup["standard"]["triple"]}/1,008 standard and {parser_lookup["adversarial"]["triple"]}/1,008 adversarial questions. '
             f'Final decisions matched on {decision_lookup["standard"]["correct"]}/1,008 and {decision_lookup["adversarial"]["correct"]}/1,008, respectively.')
    (out/"language_summary.tex").write_text(summary+"\n",encoding="utf8")
    (out/"letter_results.tex").write_text(r"\newcommand{\ParserFinding}{"+
        "; ".join(f"{r['condition']} {r['triple']}/1,008 exact triples, {r['masked']} incorrect parses with matching decisions" for r in parser_all)+
        r"}"+"\n"+r"\newcommand{\CFFinding}{Full-policy Qwen produced "+str(len(valid))+r"/200 independently verified flips.}",encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db",required=True,type=Path)
    parser.add_argument("--out",required=True,type=Path)
    args=parser.parse_args()
    export(args.db.resolve(),args.out)

