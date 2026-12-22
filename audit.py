"""Reproduce structured evidence and audit it against ABAC Lab at the pinned commit."""
import argparse
import csv
import gzip
import json
import sys
import tempfile
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from urllib.request import urlopen

import policy as p
from study import Study, LABELS, P, D, I, ABAC_REV, triple, score_cf


def native_engine():
    root = Path(tempfile.gettempdir()) / ("abac-lab-" + ABAC_REV)
    for name in ("core/myabac.py", "core/user.py", "core/res.py", "core/rule.py", "DATASETS/healthcare/healthcare.abac"):
        path = root / name
        if not path.exists():
            path.parent.mkdir(exist_ok=True, parents=True)
            base = f"https://raw.githubusercontent.com/ABAC-Lab-Admin/ABAC-Lab/{ABAC_REV}/"
            with urlopen(base + name, timeout=45) as result:
                content = result.read()
            path.write_bytes(content)
    sys.path.insert(0, str(root))
    from core.myabac import parse_abac_file, process_request
    policy_path = root / "DATASETS/healthcare/healthcare.abac"
    def policy_lines(text):
        return [line.strip() for line in text.splitlines() if line.strip().startswith(("userAttrib(", "resourceAttrib(", "rule("))]
    assert policy_lines(p.DEFAULT_ABAC_TEXT) == policy_lines(policy_path.read_text("utf8"))
    managers = parse_abac_file(policy_path)
    return lambda fields: process_request(",".join(fields.values()), *managers)


def write_csv(path, rows):
    with path.open("w", encoding="utf8", newline="") as file:
        writer = csv.DictWriter(file, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(out):
    out.mkdir(exist_ok=True, parents=True)
    study = Study()
    native = native_engine()
    previous = p.DeterministicABACEvaluator(study.policy)
    previous._pred_covers = previous._pred_overlap
    totals, missing, native_table, transitions, path_table = [defaultdict(Counter) for _ in range(5)]
    differences, matches, alignment, former = [Counter() for _ in range(4)]
    parents, examples = {}, {}
    with gzip.open(out / "structured_records.jsonl.gz", "wt", encoding="utf8") as log:
        for key, items in (("complete", study.items), ("deleted", study.builder.generate_incomplete_requests())):
            for idx, item in enumerate(items):
                name, req = item["name"], item["request"]
                result = study.engine.evaluate(req)
                label = result.decision.value
                ref = study.ref.decide(req).value
                contract, ok, _ = study.checked_contract(req)
                before = previous.evaluate(req).decision.value
                differences[key] += before != label
                matches[key] += ref == label
                alignment[key] += ok
                totals[key][label] += 1
                traces = [study.engine._eval_rule(r, req) for r in study.policy.rules]
                fields = sorted({f for t in traces if study.engine._is_relevant(t) for pr in t.predicates for f in pr.missing_fields})
                if fields:
                    missing[key][label] += 1
                upstream = parent = path = None
                if key == "complete":
                    parents[name] = label
                    upstream = native(triple(req))
                    native_table[label][upstream] += 1
                    if idx < 300:
                        former[label] += 1
                    if fields and label not in examples:
                        examples[label] = dict(case=name, missing=fields, explanation=result.explanation)
                else:
                    base, path = name.removeprefix("incomplete::").split("::drop::")
                    parent = parents[base]
                    transitions[parent][label] += 1
                    path_table[path][label] += 1
                row = dict(case=name, cohort=key, request=req, decision=label, previous=before, reference=ref,
                           upstream=upstream, parent_decision=parent, deleted_path=path, relevant_missing=fields,
                           contract_aligned=ok, trace=asdict(result), contract=contract)
                log.write(json.dumps(row) + "\n")
    cf = []
    for item in study.items[:200]:
        proposed = study.cf.find_minimal_flip(item["request"])
        status, minimal, size = score_cf(study, item["request"], proposed["changes"])
        cf.append(dict(case=item["name"], status=status, minimal=minimal, size=size, changes=json.dumps(proposed["changes"])))
    write_csv(out/"counterfactual_search.csv", cf)
    for name, tab in (("cohorts", totals), ("missing", missing), ("parent_transitions", transitions), ("deletions", path_table)):
        write_csv(out/(name+".csv"), [{"group":k, **{label: row[label] for label in LABELS}} for k,row in tab.items()])
    write_csv(out/"upstream.csv", [{"study":k, "Permit":native_table[k][P], "Deny":native_table[k][D]} for k in LABELS])
    summary = dict(cohorts=totals, eligible_missing=missing, reference_matches=matches, verified_contracts=alignment,
                   operator_changes=differences, upstream=native_table, transitions=transitions, deletions=path_table,
                   first300=former, examples=examples, counterfactual=dict(attempts=len(cf),
                   flips=sum(r["status"]=="valid flip" for r in cf), minimal=sum(r["minimal"] for r in cf),
                   sizes=dict(Counter(r["size"] for r in cf))), upstream_commit=ABAC_REV)
    for key, n in (("complete",1008), ("deleted",1412)):
        if sum(totals[key].values()) != n or matches[key] != n or alignment[key] != n:
            raise RuntimeError(f"Structured audit failed: {key}; inspect {out}")
    contexts = []
    for method in ("Archived KG", "KG RAG", "Text RAG"):
        for condition in ("standard", "adversarial"):
            found = 0
            for idx, item in enumerate(study.items[:300]):
                req = item["request"]
                question = p.render_question_from_request(req)
                if condition == "adversarial":
                    question = p.make_adversarial_question(question, idx)
                supplied = {packet["id"] for packet in study.evidence(question, method)}
                both = {"UG::" + req["subject"]["uid"], "RG::" + req["resource"]["uid"]}
                found += both <= supplied
            contexts.append(dict(method=method, condition=condition, cases=300, both_entity_packets=found))
    write_csv(out/"retrieval_contexts.csv", contexts)
    summary["retrieval_contexts"] = contexts
    (out/"audit.json").write_text(json.dumps(summary,indent=2),encoding="utf8")
    print(json.dumps(summary,indent=2))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=Path(__file__).parent/"results")
    run(parser.parse_args().out)

