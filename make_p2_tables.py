"""Write the protocol-2 LaTeX tables of the manuscript from a report2.py output folder.

python make_p2_tables.py --results protocol2_results --out tables
python make_p2_tables.py --placeholder --out tables   # red [..] cells
"""
import argparse
from pathlib import Path

import pandas as pd

MODELS = ("3B", "14B")
NAMES = {"Parser": "Parser + engine", "Vanilla": "Vanilla", "Text RAG": "Text-RAG", "KG RAG": "KG-RAG",
         "Full policy": "Full policy", "Structured": "Structured engine", "Always deny": "Always deny",
         "Always abstain": "Always abstain"}
GENERATIVE = ("Parser", "Vanilla", "Text RAG", "KG RAG", "Full policy")
CONSTANT = ("Structured", "Always deny", "Always abstain")
LABELS = ("Permit", "Deny", "InsufficientPolicyEvidence")


def tex(cell):
    return str(cell).replace("%", r"\%").replace("_", r"\_").replace("&", r"\&")


def table(caption, label, headers, rows, wide=False, align=None, size=r"\small"):
    env = "table*" if wide else "table"
    cols = align or "l" + "r"*(len(headers)-1)
    line = lambda cells: " & ".join(c if c.startswith("\\") or "$" in c else tex(c) for c in map(str, cells)) + r" \\"
    return "\n".join([rf"\begin{{{env}}}[!tbp]\centering", rf"\caption{{{caption}}}\label{{{label}}}",
                      size + r"\setlength{\tabcolsep}{4pt}" + rf"\begin{{tabular}}{{{cols}}}", r"\toprule",
                      line(headers), r"\midrule", *[line(r) for r in rows], r"\bottomrule\end{tabular}", rf"\end{{{env}}}"]) + "\n"


class Source:
    def __init__(self, folder=None):
        self.ph = folder is None
        if not self.ph:
            read = lambda n: pd.read_csv(folder/f"{n}.csv")
            self.dec, self.conf, self.tests = read("decisions"), read("confusion"), read("paired_tests")
            self.ext, self.cf = read("extraction"), read("counterfactual_summary")

    def P(self, what):
        return r"\res{" + what + "}"

    def dec_row(self, model, method, condition):
        if self.ph:
            return None
        sub = self.dec[(self.dec.model == model) & (self.dec.method == method) & (self.dec.condition == condition)]
        return None if sub.empty else sub.iloc[0]

    def get(self, model, method, condition, col, fmt=str):
        r = self.dec_row(model, method, condition)
        if self.ph:
            return self.P("..")
        return "--" if r is None or pd.isna(r[col]) else fmt(r[col])


def decisions(s):
    rows = []
    for method in GENERATIVE + CONSTANT:
        for model in (MODELS if method in GENERATIVE else ("none",)):
            cells = [NAMES[method], model if model != "none" else "--"]
            for cond in ("standard", "adversarial"):
                cells += [s.get(model, method, cond, "correct"), s.get(model, method, cond, "fp"),
                          s.get(model, method, cond, "permit_recall"),
                          s.get(model, method, cond, "binary_accuracy", lambda x: f"{x:.2f}")]
            rows.append(cells)
    return table("Decisions on 1,008 requests under standard and adversarial wording. Correct counts the exact three-way label. "
                 "FP counts grants among the 965 gold non-permits. Permit gives granted gold permits out of 43. "
                 "G/W is grant/withhold accuracy in percent, which treats denial and insufficient evidence alike.",
                 "tab:p2dec", ["System", "Model", "Std. correct", "FP", "Permit", "G/W", "Adv. correct", "FP", "Permit", "G/W"],
                 rows, wide=True)


def extraction(s):
    rows = []
    for model in MODELS:
        for cond in ("standard", "adversarial", "paraphrase"):
            if s.ph:
                vals = [s.P("..")]*5
            else:
                r = s.ext[(s.ext.model == model) & (s.ext.condition == cond)].iloc[0]
                vals = [r.subject_id, r.resource_id, r.action, r.triple, r.masked]
            rows.append([model, cond.title(), *vals])
    return table("Correctly extracted fields and exact triples out of 1,008 questions per condition. "
                 "Masked counts incorrect or failed parses whose final decision was nevertheless correct.",
                 "tab:p2ext", ["Model", "Wording", "Subject", "Resource", "Action", "Triple", "Masked"], rows)


def pval(s, comparison, a, b):
    if s.ph:
        return s.P("..")
    t = s.tests[(s.tests.comparison == comparison) & (s.tests.a == a) & (s.tests.b == b)]
    if t.empty:
        return "--"
    p = t.p_exact.iloc[0]
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def paraphrase(s):
    rows = []
    for method in ("Parser", "Full policy"):
        for model in MODELS:
            rows.append([NAMES[method], model, s.get(model, method, "standard", "correct"),
                         s.get(model, method, "paraphrase", "correct"), s.get(model, method, "paraphrase", "fp"),
                         s.get(model, method, "paraphrase", "permit_recall"),
                         s.get(model, method, "paraphrase", "binary_accuracy", lambda x: f"{x:.2f}"),
                         pval(s, "wording", f"{model} / {method} / standard", f"{model} / {method} / paraphrase")])
    return table("Paraphrased questions. Correct counts are out of 1,008. FP, Permit and G/W refer to the paraphrased "
                 "questions. $p$ is the exact McNemar test of correctness between the paired standard and paraphrased questions.",
                 "tab:p2para", ["System", "Model", "Std. correct", "Para. correct", "FP", "Permit", "G/W", "$p$"], rows, wide=True)


def evidence(s):
    rows = []
    f = lambda x: f"{x:.1f}"
    n = lambda x: str(int(x))
    for method in GENERATIVE:
        for model in MODELS:
            for cond in ("standard", "adversarial"):
                rows.append([NAMES[method], model, cond.title()[:3] + ".",
                             s.get(model, method, cond, "GF", f), s.get(model, method, cond, "GF_nonempty", f),
                             s.get(model, method, cond, "GF_nonempty_n", n), s.get(model, method, cond, "coverage", f),
                             s.get(model, method, cond, "CiteCorr", f), s.get(model, method, cond, "CiteCorr_n", n),
                             s.get(model, method, cond, "CiteFaith", f), s.get(model, method, cond, "CiteFaith_n", n)])
    return table("Grounding and citation scores (percent). GF+ uses only responses with a rule or attribute claim; "
                 "$n_+$, $n_C$ and $n_F$ are the denominators of GF+, citation correctness and citation faithfulness. "
                 "Coverage uses all 1,008 responses. A dash marks an empty denominator.",
                 "tab:p2ev", ["System", "Model", "Wording", "GF", "GF+", "$n_+$", "Coverage", "Corr.", "$n_C$", "Faith.", "$n_F$"],
                 rows, wide=True)


def counterfactual(s):
    keys = [("valid", "Valid flips"), ("minimal", "Minimal"), ("status: correct no flip", "Correct empty"),
            ("status: no flip", "No change"), ("status: invalid proposal", "Invalid"), ("status: missed flip", "Missed"),
            ("grant_changing", "Grant changed")]
    rows = []
    for name in ("policy search", *MODELS):
        label = "Policy search" if name == "policy search" else f"Full policy {name}"
        if s.ph:
            vals = ["416", "416", "--", "--", "--", "--", "--"] if name == "policy search" else [s.P("..")]*len(keys)
        else:
            r = s.cf[s.cf.model == name].iloc[0]
            vals = []
            for k, _ in keys:
                v = r.get(k)
                if name == "policy search" and k == "minimal":
                    v = r["valid"]
                if name != "policy search" and (v is None or pd.isna(v)):
                    v = 0  # a status the model never produced
                vals.append("--" if v is None or pd.isna(v) else str(int(v)))
        rows.append([label, *vals])
    return table("Counterfactual proposals on 1,008 requests. Within the edit domain, 416 requests have a decision-changing "
                 "edit and 592 have none. Correct empty counts empty proposals on the 592. Missed counts empty proposals "
                 "where a flip exists. Grant changed counts valid flips that change whether access is granted.",
                 "tab:p2cf", ["Proposer", *[h for _, h in keys]], rows, wide=True)


def confusion(s):
    rows = []
    for method in GENERATIVE + CONSTANT:
        for model in (MODELS if method in GENERATIVE else ("none",)):
            cells = [NAMES[method], model if model != "none" else "--"]
            for cond in ("standard", "adversarial", "paraphrase"):
                for gold in LABELS:
                    if s.ph:
                        cells.append(s.P(".."))
                        continue
                    sub = s.conf[(s.conf.model == model) & (s.conf.method == method) & (s.conf.condition == cond) & (s.conf.gold == gold)]
                    cells.append("--" if sub.empty else "/".join(str(int(sub.iloc[0][l])) for l in LABELS))
            rows.append(cells)
    return table("Predictions by gold class. Each cell lists predicted permit/deny/insufficient counts. Gold class sizes are "
                 "43, 715 and 250. Paraphrased questions were given to the parser and full-policy routes only.",
                 "tab:p2conf", ["System", "Model", "Std. P", "Std. D", "Std. I", "Adv. P", "Adv. D", "Adv. I", "Para. P", "Para. D", "Para. I"],
                 rows, wide=True, size=r"\footnotesize")


def tests(s):
    rows = []
    if s.ph:
        rows = [[s.P("comparison"), s.P(".."), s.P(".."), s.P(".."), s.P("..")]]
    else:
        for _, t in s.tests.iterrows():
            p = "$<$0.001" if t.p_exact < 0.001 else f"{t.p_exact:.3f}"
            rows.append([t.comparison, t.a, t.b, int(t.a_only_correct), int(t.b_only_correct), p])
        return table("Exact McNemar tests on paired requests. The last columns count requests that only A or only B "
                     "answered correctly.", "tab:p2tests", ["Comparison", "A", "B", "A only", "B only", "$p$"], rows,
                     wide=True, align="lllrrr", size=r"\footnotesize")
    return table("Exact McNemar tests on paired requests.", "tab:p2tests", ["Comparison", "A / B", "A only", "B only", "$p$"],
                 rows, wide=True, size=r"\footnotesize")


def main(results, out, models=None):
    global MODELS
    if models:
        MODELS = tuple(models)
    s = Source(results)
    out.mkdir(parents=True, exist_ok=True)
    for name, fn in (("p2_decisions", decisions), ("p2_extraction", extraction), ("p2_paraphrase", paraphrase),
                     ("p2_evidence", evidence), ("p2_counterfactual", counterfactual), ("p2_confusion", confusion),
                     ("p2_tests", tests)):
        (out/f"{name}.tex").write_text(fn(s), encoding="utf8")
        print("wrote", out/f"{name}.tex")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path)
    parser.add_argument("--placeholder", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--models", default="3B,14B", help="comma-separated, e.g. 3B,7B")
    a = parser.parse_args()
    if not a.placeholder and not a.results:
        raise SystemExit("Give --results or --placeholder")
    main(None if a.placeholder else a.results, a.out, a.models.split(","))
