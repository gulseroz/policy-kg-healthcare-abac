"""Build the manuscript's structured and historical exhibits from their source records."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

from report import table
from study import LABELS, P, D, I


def build(out):
    here=Path(__file__).resolve().parent
    audit=json.loads((here/"results/audit.json").read_text("utf8"))
    out.mkdir(parents=True,exist_ok=True)
    def counts(row):
        return [row.get(l,0) for l in LABELS]
    rows=[]
    for key,label in (("complete","Non-ablated"),("deleted","One deletion")):
        vals=counts(audit["cohorts"][key])
        rows.append([label,*vals,f'{audit["reference_matches"][key]:,}/{sum(vals):,}'])
    tabs=table("Structured outcomes and agreement with the separately coded three-valued reference. P, D and I denote permit, deny and insufficient evidence.",
               "tab:structured",["Set","P","D","I","Agreement"],rows)
    tabs+=table("Native ABAC Lab decisions by study outcome on 1,008 non-ablated requests.",
                "tab:native",["Study outcome","Native permit","Native deny"],[[label,audit["upstream"][l].get(P,0),audit["upstream"][l].get(D,0)] for l,label in zip(LABELS,["Permit","Deny","Insufficient evidence"])])
    tabs+=table("Decisions after one deletion, grouped by the decision on the parent request. Each parent can yield several deletion cases.",
               "tab:transitions",["Parent decision","Permit","Deny","Insufficient"],
               [[label,*counts(audit["transitions"][l])] for l,label in zip(LABELS,["Permit","Deny","Insufficient evidence"])])
    (out/"structured.tex").write_text(tabs.replace("[tbp]", "[!htbp]"),encoding="utf8")
    def archive(name):
        path,=(here/"original_submission_results").glob("*_"+name+".csv")
        with path.open(encoding="utf8",newline="") as stream:
            return {r["Method"]:r for r in csv.DictReader(stream)}
    dec=archive("table1_main_decision")
    adv=archive("table4_adversarial")
    faith=archive("table2_faithfulness")
    cit=archive("table3_citations")
    names={"VanillaLLM":"Vanilla","TextRAG":"Text-RAG","KGRAG":"KG-RAG","PolicyKGGuardrails":"Parser + engine"}
    hist=table("Archived 300-request comparison. Entries are percentages of all 300 cases. FP denotes an erroneous permit. I denotes any returned insufficient outcome, including fallbacks.",
           "tab:archive",["System","Acc.","FP","I","Adv. acc.","Adv. FP","Adv. I"],
           [[label,*[f"{float(tab[m][k]):.2f}" for tab,k in ((dec,"Acc (%)"),(dec,"FPR (%)"),(dec,"Abstain (%)"),(adv,"Acc (%)"),(adv,"FPR (%)"),(adv,"Abstain (%)"))]] for m,label in names.items()],True)
    hist+=table("Historical standard confusion counts determined by the saved aggregates and gold labels. Cells list predicted permit/deny/insufficient counts in that order.",
               "tab:old-confusion",["System","Permit","Deny","Insuff."],
               [["Vanilla / deny","0/18/0","0/205/0","0/77/0"],
                ["KG-RAG / abstain","0/0/18","0/0/205","0/0/77"],
                ["Parser + engine","18/0/0","0/205/0","0/0/77"]])
    hist+=table("Historical evidence scores (percent). GF is grounding faithfulness, RP and AP are rule and attribute precision, and KH is a vocabulary violation. GF-A uses the paired adversarial wording.",
           "tab:oldmetrics",["System","GF","RP","AP","KH","GF-A"],[[label,*[f"{float(row):.2f}" for row in [faith[m][k] for k in ("GF (%)","Prec_rule (%)","Prec_attr (%)","KGHallu (%)")]+[adv[m]["GF (%)"]]]] for m,label in names.items()])
    hist+=table("Historical citation fields (percent). Dashes indicate zero eligible cases. The archive omitted vanilla from this table.",
               "tab:oldcite",["System","Coverage","Corr.","Faith.","Unsup."],[[names[m],*[f"{float(row[k]):.2f}" if row[k] else "--" for k in ("Citation Coverage (%)","CiteCorr (%)","CiteFaith (%)","Unsupported-Claim Rate (%)")]] for m,row in cit.items()])
    hist+=table("Constant decision controls. Accuracy equals the prevalence of the predicted class. Correct counts apply to both wordings.",
            "tab:controls",["System","Correct / 300","Correct / 1,008"],[[name,audit["first300"][k],audit["cohorts"]["complete"][k]] for k,name in ((D,"Always deny"),(I,"Always abstain"))])
    (out/"historical.tex").write_text(hist.replace("[tbp]", "[!htbp]"),encoding="utf8")
    paths=sorted(audit["deletions"],key=lambda k:(not k.startswith("subject."),k))
    labels=[s.replace("subject.","Subject: ").replace("resource.","Resource: ").replace("treatingTeam","treating team").replace("agentFor","agent for").replace("uid","identifier") for s in paths]
    fig,ax=plt.subplots(figsize=(7.1,3.55))
    base=np.zeros(len(paths)); y=np.arange(len(paths))
    for key,color,label in ((P,"#16715a","Permit"),(D,"#596779","Deny"),(I,"#d16a24","Insufficient evidence")):
        val=np.array([audit["deletions"][k].get(key,0) for k in paths])
        ax.barh(y,val,left=base,color=color,label=label,height=.69)
        base+=val
    for idx,total in enumerate(base):
        ax.text(total+4,idx,str(int(total)),va="center",fontsize=8)
    ax.set_yticks(y,labels);ax.invert_yaxis();ax.set_xlabel("Requests after one field deletion")
    ax.set_xlim(0,max(base)*1.14);ax.xaxis.set_major_locator(MaxNLocator(6,integer=True))
    ax.spines[["top","right","left"]].set_visible(False);ax.tick_params(axis="y",length=0,labelsize=8)
    ax.set_axisbelow(True);ax.grid(axis="x",alpha=.2);ax.legend(loc="upper center",bbox_to_anchor=(.51,1.16),ncol=3,frameon=False,fontsize=9)
    fig.subplots_adjust(left=.27,right=.98,top=.88,bottom=.16)
    fig.savefig(out/"deletion_outcomes.pdf",bbox_inches="tight");plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=Path(__file__).resolve().parent/"tables")
    build(parser.parse_args().out)

