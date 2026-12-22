"""Inputs and trace scoring shared by the policy audit and Qwen evaluation."""
from __future__ import annotations

import copy
import json
import re
from pathlib import Path

import archived_prompts as legacy
import policy as p

LABELS = ("Permit", "Deny", "InsufficientPolicyEvidence")
P, D, I = LABELS
FIELDS = ("subject_id", "resource_id", "action")
MODEL = "Qwen/Qwen2.5-3B-Instruct"
MODEL_REV = "aa8e72537993ba99e69dfaafa59ed015b17504d1"
ABAC_REV = "3539fc9cc153f6084f9590f0aa08dca00d105fe2"
MULTI = {"subject.specialties", "subject.teams", "subject.agentFor", "resource.topics"}


def triple(request):
    return dict(zip(FIELDS, (request["subject"]["uid"], request["resource"]["uid"],
                             request["environment"]["action"])))


def vocabulary(policy):
    return {"environment.action"} | {
        f"{scope}.{key}" for scope, entities in (("subject", policy.users), ("resource", policy.resources))
        for attrs in entities.values() for key in attrs
    }


class Study:
    def __init__(self):
        self.policy = p.HealthcareABACParser().parse(p.DEFAULT_ABAC_TEXT)
        self.graph = p.TypedPolicyKG().build(self.policy)
        self.engine = p.DeterministicABACEvaluator(self.policy)
        self.ref = p.ReferenceDecisionEngine()
        self.contracts = p.ResponseContractBuilder(self.graph)
        self.factory = p.StructuredRequestFactory(self.policy)
        self.builder = p.GeneratedTestSetBuilder(self.policy)
        self.items = self.builder.generate_complete_requests()
        self.domains = p.collect_value_domains(self.policy)
        self.cf = p.CounterfactualGenerator(self.engine, self.domains)
        self.rules = [legacy.build_rule_packet_from_kg(self.graph, r.rule_id) for r in self.policy.rules]
        self.old_rules = copy.deepcopy(self.rules)
        for pred in self.old_rules[-1]["predicates"]:
            if pred["predicate_id"] == "R6.P3":
                pred.update(description="subject specialties overlap resource topics", op="OVERLAP")
        self.attrs = vocabulary(self.policy)
        self.rule_ids = {r.rule_id for r in self.policy.rules}
        self.entities = [
            {"id": f"{prefix}::{uid}", "kind": kind, "entity_id": uid, "attributes": facts}
            for prefix, kind, entities in (("UG", "subject", self.policy.users), ("RG", "resource", self.policy.resources))
            for uid, facts in entities.items()
        ]

    def predicate_attrs(self, predicates):
        return sorted({self.graph.nodes[pid][side] for pid in predicates for side in ("lhs", "rhs")
                       if self.graph.nodes[pid][side] in self.attrs})

    def expected(self, request):
        trace = self.engine.evaluate(request)
        return (trace.decision.value, trace.decisive_rule_ids,
                self.predicate_attrs([pred.predicate_id for rule in trace.rule_traces for pred in rule.predicates]))

    def checked_contract(self, request):
        trace = self.engine.evaluate(request)
        contract = self.contracts.build(request, trace).model_dump()
        # Reconstruct decisive predicates from independently read graph operands and request facts.
        statuses = {}
        for rule in self.policy.rules:
            rid = rule.rule_id
            vals = {}
            for pid in self.graph.successors(f"C::{rid}"):
                pred = self.graph.nodes[pid]
                vals[pid] = graph_predicate(pred, request)
            if False in (vals[f"{rid}.P1"], vals[f"{rid}.P2"]):
                continue
            statuses[rid] = vals
        status = {r: False if False in v.values() else None if None in v.values() else True
                  for r, v in statuses.items()}
        decision = P if True in status.values() else I if None in status.values() else D
        decisive = [rid for rid, s in status.items() if s is {P: True, I: None, D: False}[decision]]
        selected = {rid: {pid: {True: "TRUE", False: "FALSE", None: "UNKNOWN"}[val]
                          for pid, val in statuses[rid].items() if val is {P: True, I: None, D: False}[decision]}
                    for rid in decisive}
        wanted_tags = {f"SG::{rid} {rid} {pid}" for rid, vals in selected.items() for pid in vals}
        expected_cites = {f"SG::{r}" for r in decisive}
        approved = (contract["decision"] == decision and set(contract["decisive_rules"]) == set(decisive)
                    and set(contract["citations"]) == expected_cites and set(contract["supports"]) == wanted_tags
                    and {x["rule"]: x["eval"] for x in contract["decisive_predicates"]} == selected
                    and all(set(x["predicate_ids"]) == set(x["eval"]) for x in contract["decisive_predicates"])
                    and {x["id"]: x["rule_ids"] for x in contract["evidence_subgraphs"]}
                    == {f"SG::{r}": [r] for r in decisive})
        return contract, approved, self.predicate_attrs([pid for vals in selected.values() for pid in vals])

    def evidence(self, question, method):
        if method in ("Vanilla", "Archived vanilla", "Parser"):
            return []
        if method == "Archived KG":
            return legacy.retrieve_kg_packets(question, self.old_rules, k=8)
        if method == "Full policy":
            return self.rules + self.entities
        # Exact token matches avoid e.g. treating a patient ID inside a record ID as the subject.
        tokens = set(re.findall(r"\w+", question.lower()))
        matched = [e for e in self.entities if e["entity_id"].lower() in tokens]
        lower = question.lower()
        action = "read" if re.search(r"\bread\b", lower) else "addItem" if re.search(r"\badd (?:an? )?item\b", lower) else "addNote" if re.search(r"\badd (?:a )?note\b", lower) else None
        relevant = [packet for rule, packet in zip(self.policy.rules, self.rules) if rule.action == action]
        pool = self.rules + self.entities
        ranked = sorted(pool, key=lambda x: (-legacy.overlap_score(question, json.dumps(x)), x["id"]))
        chosen = {e["id"]: e for e in matched + relevant}
        for entry in ranked:
            chosen.setdefault(entry["id"], entry)
        return list(chosen.values())[:10 if method == "Text RAG" else 8]

    def fact_text(self, packet):
        if "attributes" in packet:
            facts = ", ".join(f"{key}={json.dumps(val, ensure_ascii=False)}" for key, val in packet["attributes"].items())
            return f"[{packet['id']}] {packet['kind']} {packet['entity_id']}: {facts}"
        clauses = [pred["description"] for pred in packet["predicates"]]
        return f"[{packet['id']}] {packet['rule_id']} permits when " + " AND ".join(clauses) + "."


def graph_predicate(pred, request):
    def operand(ref):
        return ref[6:] if ref.startswith("const:") else p.get_path(request, ref)
    a, b = operand(pred["lhs"]), operand(pred["rhs"])
    if a is None or b is None:
        return None
    if pred["op"] == "EQ":
        return a == b
    left, right = p.normalize_to_set(a), p.normalize_to_set(b)
    if pred["op"] == "SUPERSET":
        return right.issubset(left)
    if pred["op"] == "CONTAINS":
        return b in left
    if pred["op"] == "OVERLAP":
        return bool(left & right)
    raise ValueError(pred["op"])


def parse_output(raw):
    try:
        first, last = raw.index("{"), raw.rindex("}")
        data = json.loads(raw[first:last+1])
    except (ValueError, TypeError):
        return {}, "malformed JSON"
    return (data, "valid") if isinstance(data, dict) else ({}, "malformed JSON")


def score_cf(study, request, changes):
    if not isinstance(changes, list) or not 1 <= len(changes) <= 2:
        return "invalid proposal", False, 0
    mutated = copy.deepcopy(request)
    seen = set()
    for edit in changes:
        if not isinstance(edit, dict) or set(edit) != {"path", "value"}:
            return "invalid proposal", False, 0
        path, val = edit["path"], edit["value"]
        if not isinstance(path, str) or path not in study.cf.CANDIDATE_PATHS or path in seen:
            return "invalid proposal", False, 0
        allowed = study.cf._candidate_values(request, path)
        if len(changes) == 2:
            allowed = allowed[:3]
        if val not in allowed:
            return "invalid proposal", False, 0
        seen.add(path)
        p.set_path(mutated, path, val)
    valid = study.ref.decide(mutated) != study.ref.decide(request)
    if not valid:
        return "no flip", False, len(changes)
    if len(changes) == 1:
        return "valid flip", True, 1
    for path in study.cf.CANDIDATE_PATHS:
        for val in study.cf._candidate_values(request, path):
            alt = copy.deepcopy(request)
            p.set_path(alt, path, val)
            if study.ref.decide(alt) != study.ref.decide(request):
                return "valid flip", False, 2
    return "valid flip", True, 2

