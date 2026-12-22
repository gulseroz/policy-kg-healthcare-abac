"""Historical prompt builders transcribed from the submitted Colab export."""
from __future__ import annotations
import json
import math
import re

def tokenize_for_retrieval(text: str) -> List[str]:
    return re.findall(r"[A-Za-z0-9_.]+", text.lower())

def overlap_score(query: str, text: str) -> float:
    q = set(tokenize_for_retrieval(query))
    t = set(tokenize_for_retrieval(text))
    if not q or not t:
        return 0.0
    return len(q & t) / math.sqrt(len(q) * len(t))

def build_rule_packet_from_kg(kg: nx.DiGraph, rule_id: str) -> Dict[str, Any]:
    cond_node = f"C::{rule_id}"
    preds = []

    if cond_node in kg:
        for child in kg.successors(cond_node):
            if kg.nodes[child].get("type") == "AtomicPredicate":
                preds.append({
                    "predicate_id": child,
                    "description": kg.nodes[child].get("description", ""),
                    "lhs": kg.nodes[child].get("lhs", ""),
                    "rhs": kg.nodes[child].get("rhs", ""),
                    "op": kg.nodes[child].get("op", ""),
                })

    return {
        "id": f"SG::{rule_id}",
        "kind": "rule_packet",
        "rule_id": rule_id,
        "predicates": preds,
    }

def retrieve_kg_packets(query, RULE_PACKETS, k=8) -> List[Dict[str, Any]]:
    action_bonus = {"read": 0.0, "additem": 0.0, "addnote": 0.0}
    q_lower = query.lower()
    if "read" in q_lower:
        action_bonus["read"] = 1.0
    if "add item" in q_lower or "additem" in q_lower:
        action_bonus["additem"] = 1.0
    if "add note" in q_lower or "addnote" in q_lower:
        action_bonus["addnote"] = 1.0

    scored = []
    for packet in RULE_PACKETS:
        text = " ".join(
            [packet["rule_id"]]
            + [p["description"] for p in packet["predicates"]]
        )
        score = overlap_score(query, text)
        rid = packet["rule_id"]
        if rid in {"R5", "R6"}:
            score += action_bonus["read"]
        elif rid in {"R1", "R2"}:
            score += action_bonus["additem"]
        elif rid in {"R3", "R4"}:
            score += action_bonus["addnote"]
        scored.append((score, packet))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [item for _, item in scored[:k]]

def vanilla(question):
    system_prompt = f'\nYou are answering healthcare ABAC access-control questions.\n\nReturn ONLY JSON with keys:\n- decision\n- explanation\n- cited_rules\n- cited_attributes\n- citations\n\nRules:\n- decision must be one of ["Permit","Deny","InsufficientPolicyEvidence"]\n- cited_rules must be a list of rule IDs if you mention any\n- cited_attributes must be a list of attribute names if you mention any\n- citations must be a list of citation IDs if you mention any\n- do not output extra keys\n'.strip()
    user_prompt = question
    return system_prompt, user_prompt, 220

def legacy_kg(question, packets):
    retrieved = retrieve_kg_packets(question, packets, k=8)
    retrieved_ids = [x['id'] for x in retrieved]
    context = json.dumps(retrieved, indent=2)
    system_prompt = '\nYou are a healthcare ABAC assistant using retrieved rule-centered Policy-KG packets only.\n\nReturn ONLY JSON with keys:\n- decision\n- explanation\n- cited_rules\n- cited_attributes\n- citations\n\nRules:\n- Use only the retrieved KG packets\n- If evidence is insufficient, output InsufficientPolicyEvidence\n- citations must use the retrieved packet IDs\n'.strip()
    user_prompt = f'\nQuestion:\n{question}\n\nRetrieved KG packets:\n{context}\n'.strip()
    return system_prompt, user_prompt, 260

def parser(query, policy):
    subject_ids = sorted(policy.users.keys())
    resource_ids = sorted(policy.resources.keys())
    system_prompt = f'\nYou extract healthcare ABAC request fields from a user question.\n\nReturn ONLY JSON with exactly these keys:\n- subject_id\n- resource_id\n- action\n\nRules:\n- subject_id must be one of: {subject_ids}\n- resource_id must be one of: {resource_ids}\n- action must be one of: ["read", "addItem", "addNote"]\n- If any field cannot be determined confidently, set it to null\n- Do not invent IDs\n- Do not add extra keys\n'.strip()
    return system_prompt, query, 120

