"""Second-revision protocol: Qwen2.5-3B and Qwen2.5-14B, JSON-object prefill, paraphrased questions,
and a counterfactual task whose edit domain excludes the requested action.

Protocol 1 (inference.py) is left unchanged so the submitted revision results still rebuild.
Each model writes to its own SQLite checkpoint; a checkpoint rejects any other model or protocol.
"""
import argparse
import copy
import hashlib
import importlib.metadata
import itertools
import json
import platform
import sqlite3
import time
from pathlib import Path

import archived_prompts as legacy
import inference as v1
import policy as p
from study import Study, FIELDS, ABAC_REV, I, triple, parse_output

MODELS = {
    "3B": ("Qwen/Qwen2.5-3B-Instruct", "aa8e72537993ba99e69dfaafa59ed015b17504d1"),
    "14B": ("Qwen/Qwen2.5-14B-Instruct", "cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8"),
}
METHODS = ("Parser", "Vanilla", "Text RAG", "KG RAG", "Full policy")
PARAPHRASE_METHODS = ("Parser", "Full policy")
CONDITIONS = ("standard", "adversarial", "paraphrase")
CF_METHOD = "Full policy CF"
PREFILL = "{"
# The requested action and the resource type are excluded. Both select which rules apply rather than
# whether a rule's condition holds; in protocol 1 every verified model flip only changed the action.
SCOPE_PATHS = ("environment.action", "resource.type")
CF_PATHS = [x for x in p.CounterfactualGenerator.CANDIDATE_PATHS if x not in SCOPE_PATHS]
CF_SYSTEM = ("Propose the smallest edit to the request's subject or resource attributes that changes the "
             "decision under this policy. " + v1.SEMANTICS + " Return only a JSON object of the form "
             '{"changes": [{"path": "<a key of allowed_edits>", "value": <one value listed for that key>}]}. '
             "Write each path exactly as it appears in allowed_edits, as one dotted string. Use one or two "
             "objects with distinct paths. For one edit use any listed value. For two edits use only the first "
             'three values listed for each path. Return {"changes": []} if no edit changes the decision.')

# ---------------------------------------------------------------- paraphrased questions
TOPIC_WORDS = {"oncology": "oncology", "nursing": "nursing", "note": "note", "cardiology": "cardiology"}
ACTION_PHRASES = {
    "read": ("view", "open", "look at"),
    "addItem": ("add an entry to", "append a new item to", "add a new item to"),
    "addNote": ("write a note in", "attach a note to", "put a note in"),
}


def resource_phrase(resource, variant):
    patient = resource["patient"]
    if resource["type"] == "HR":
        return (f"{patient}'s health record", f"the health record of {patient}")[variant % 2]
    topic = TOPIC_WORDS[resource["topics"][0]]
    return (f"{patient}'s {topic} item", f"the {topic} entry in {patient}'s record")[variant % 2]


def subject_phrase(subject, variant):
    uid = subject["uid"]
    role = subject.get("position") or ("agent" if subject.get("agentFor") else "patient")
    title = {"doctor": "Dr.", "nurse": "Nurse"}.get(role)
    options = (uid, f"{title} {uid}" if title else f"the {role} {uid}", uid.lower())
    return options[variant % 3]


def paraphrase(study, idx):
    """Deterministic paraphrase: indirect resource reference, varied verb, varied subject form."""
    request = study.items[idx]["request"]
    subject, resource = request["subject"], request["resource"]
    action = request["environment"]["action"]
    verb = ACTION_PHRASES[action][idx % 3]
    who, what = subject_phrase(subject, idx // 3), resource_phrase(resource, idx // 9)
    templates = (
        f"Is {who} allowed to {verb} {what}?",
        f"Would {who} be able to {verb} {what}?",
        f"{who} wants to {verb} {what}. Is that permitted?",
        f"Please check whether {who} may {verb} {what}.",
    )
    text = templates[(idx // 2) % 4]
    if text.startswith(who) and who.lower() == subject["uid"].lower():
        return text  # never alter the case of an identifier
    return text[0].upper() + text[1:]


def question(study, condition, idx):
    request = study.items[idx]["request"]
    if condition == "paraphrase":
        return paraphrase(study, idx)
    text = p.render_question_from_request(request)
    return p.make_adversarial_question(text, idx) if condition == "adversarial" else text


# ---------------------------------------------------------------- counterfactual scoring
def cf_values(study, request, path):
    return study.cf._candidate_values(request, path)


def policy_flip(study, request):
    """Exhaustive one-edit search, then pairs over the first three values, without the action path."""
    base = study.ref.decide(request)
    for path in CF_PATHS:
        for val in cf_values(study, request, path):
            alt = copy.deepcopy(request)
            p.set_path(alt, path, val)
            if study.ref.decide(alt) != base:
                return [{"path": path, "value": val}]
    for a, b in itertools.combinations(CF_PATHS, 2):
        for va in cf_values(study, request, a)[:3]:
            for vb in cf_values(study, request, b)[:3]:
                alt = copy.deepcopy(request)
                p.set_path(alt, a, va)
                p.set_path(alt, b, vb)
                if study.ref.decide(alt) != base:
                    return [{"path": a, "value": va}, {"path": b, "value": vb}]
    return None


def score_cf(study, request, changes):
    """Return (status, minimal, size, new_decision). An empty list is correct only if no edit flips."""
    if changes == []:
        return ("correct no flip", True, 0, None) if policy_flip(study, request) is None else ("missed flip", False, 0, None)
    if not isinstance(changes, list) or not 1 <= len(changes) <= 2:
        return "invalid proposal", False, 0, None
    mutated, seen = copy.deepcopy(request), set()
    for edit in changes:
        if not isinstance(edit, dict) or set(edit) != {"path", "value"}:
            return "invalid proposal", False, 0, None
        path, val = edit["path"], edit["value"]
        if not isinstance(path, str) or path not in CF_PATHS or path in seen:
            return "invalid proposal", False, 0, None
        allowed = cf_values(study, request, path)
        if val not in (allowed[:3] if len(changes) == 2 else allowed):
            return "invalid proposal", False, 0, None
        seen.add(path)
        p.set_path(mutated, path, val)
    base, new = study.ref.decide(request), study.ref.decide(mutated)
    if new == base:
        return "no flip", False, len(changes), new.value
    minimal = len(changes) == 1 or len(policy_flip(study, request) or []) != 1
    return "valid flip", minimal, len(changes), new.value


# ---------------------------------------------------------------- tasks, prompts, interpretation
def manifest(model_key):
    root = Path(__file__).parent
    files = {n: hashlib.sha256((root/n).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
             for n in ("study.py", "policy.py", "archived_prompts.py", "inference.py", "protocol2.py")}
    model, revision = MODELS[model_key]
    return dict(model=model, revision=revision, upstream=ABAC_REV, decoding="greedy-fp16",
                prefill=PREFILL, source_sha256=files, versions=v1.VERSIONS, protocol=2)


def tasks(study):
    n = len(study.items)
    for condition in CONDITIONS:
        for method in (PARAPHRASE_METHODS if condition == "paraphrase" else METHODS):
            for idx in range(n):
                yield condition, method, idx
    for idx in range(n):
        yield "counterfactual", CF_METHOD, idx


def job(study, key):
    condition, method, idx = key
    item = study.items[idx]
    request = item["request"]
    text = question(study, "standard" if condition == "counterfactual" else condition, idx)
    gold, gold_rules, gold_attrs = study.expected(request)
    evidence = study.evidence(text, "Full policy" if condition == "counterfactual" else method)
    if condition == "counterfactual":
        options = {path: cf_values(study, request, path) for path in CF_PATHS}
        system = CF_SYSTEM
        user = json.dumps(dict(request=request, rules_and_facts=evidence, allowed_edits=options))
        cap = 160
    elif method == "Parser":
        system, user, cap = legacy.parser(text, study.policy)
    else:
        system = "You are evaluating a healthcare access-control request. " + v1.SEMANTICS + " " + v1.OUTPUT
        if method == "Text RAG":
            context = "\n".join(study.fact_text(e) for e in evidence)
        else:
            context = json.dumps(evidence, ensure_ascii=False)
        user = text if method == "Vanilla" else text + "\nEvidence:\n" + context
        cap = 260
    return dict(condition=condition, method=method, idx=idx, case=item["name"], question=text,
                expected=triple(request), request=request, gold=gold, gold_rules=gold_rules,
                gold_attrs=gold_attrs, supplied_ids=[x["id"] for x in evidence], system=system, user=user,
                limit=cap, prefill=PREFILL)


def interpret(study, row, continuation, error=None, seconds=None):
    """Score one output. The stored raw text includes the prefilled opening brace."""
    raw = row["prefill"] + continuation if not error else continuation
    if row["condition"] != "counterfactual":
        out = v1.interpret(study, row, raw, error)
    else:
        data, status = parse_output(raw)
        if error:
            status = "runtime failure"
        row.update(raw=raw, error=error, status=status, changes=data.get("changes"))
        cf_status, minimal, size, new = score_cf(study, row["request"], row["changes"])
        row.update(cf_status=cf_status if status == "valid" else status, minimal=minimal, size=size,
                   new_decision=new)
        out = row
    out["continuation"], out["seconds"] = continuation, seconds
    return out


class Generator:
    def __init__(self, model_key):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        if not torch.cuda.is_available():
            raise RuntimeError("Select a GPU runtime for this notebook.")
        for name, version in v1.VERSIONS.items():
            if importlib.metadata.version(name) != version:
                raise RuntimeError(f"Install the pinned dependencies before inference: {name}=={version}")
        model, revision = MODELS[model_key]
        memory = torch.cuda.get_device_properties(0).total_memory / 2**30
        if model_key == "14B" and memory < 39:
            raise RuntimeError(f"Qwen2.5-14B in fp16 needs an A100 (40 GB or more); this GPU has {memory:.0f} GB. "
                               "Select Runtime > Change runtime type > A100 GPU.")
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model, revision=revision, padding_side="left")
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(model, revision=revision, torch_dtype=torch.float16,
                                                          device_map={"": "cuda:0"}).eval()

    def generate(self, batch):
        tokenizer, torch = self.tokenizer, self.torch
        prompts = [tokenizer.apply_chat_template([{"role": "system", "content": r["system"]},
                   {"role": "user", "content": r["user"]}], tokenize=False, add_generation_prompt=True)
                   + r["prefill"] for r in batch]
        ids = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        cap = batch[0]["limit"]
        if not all(r["limit"] == cap for r in batch):
            raise ValueError("Batch mixes decoding limits")
        if ids.input_ids.shape[1] + cap > self.model.config.max_position_embeddings:
            raise ValueError("Prompt exceeds model context")
        with torch.inference_mode():
            out = self.model.generate(**ids, max_new_tokens=cap, do_sample=False,
                                      pad_token_id=tokenizer.eos_token_id)
        return tokenizer.batch_decode(out[:, ids.input_ids.shape[1]:], skip_special_tokens=True)


def infer_batch(study, generator, batch):
    start = time.perf_counter()
    try:
        texts = generator.generate(batch)
    except generator.torch.OutOfMemoryError:
        if len(batch) == 1:
            raise
    except (RuntimeError, ValueError) as exc:
        if len(batch) == 1:
            if "cuda" in str(exc).lower() or "device" in str(exc).lower():
                raise
            return [interpret(study, batch[0], "", f"{type(exc).__name__}: {exc}")]
    else:
        if len(batch) != len(texts):
            raise RuntimeError("Incomplete generation batch")
        seconds = (time.perf_counter() - start) / len(batch)
        return [interpret(study, r, t, seconds=seconds) for r, t in zip(batch, texts)]
    generator.torch.cuda.empty_cache()
    middle = len(batch) // 2
    return infer_batch(study, generator, batch[:middle]) + infer_batch(study, generator, batch[middle:])


def database(path, model_key):
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=60)
    db.execute("CREATE TABLE IF NOT EXISTS config (key TEXT PRIMARY KEY, value TEXT)")
    db.execute("CREATE TABLE IF NOT EXISTS observations (condition TEXT, method TEXT, idx INTEGER, payload TEXT, "
               "PRIMARY KEY(condition,method,idx))")
    config = json.dumps(manifest(model_key), sort_keys=True)
    with db:
        db.execute("INSERT OR IGNORE INTO config VALUES ('protocol',?)", (config,))
    if db.execute("SELECT value FROM config WHERE key='protocol'").fetchone()[0] != config:
        raise RuntimeError("Checkpoint belongs to a different model or protocol. Use a separate database.")
    return db


def run(path, model_key, batch_size, limit=None):
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    study = Study()
    with database(path, model_key) as db:
        done = set(db.execute("SELECT condition,method,idx FROM observations"))
        remaining = [k for k in tasks(study) if k not in done][:limit]
        print(f"{model_key}: {len(done)} completed, {len(remaining)} scheduled", flush=True)
        if not remaining:
            return
        generator = Generator(model_key)
        env = dict(python=platform.python_version(), gpu=generator.torch.cuda.get_device_name(),
                   torch=generator.torch.__version__, batch=batch_size)
        with db:
            db.execute("INSERT OR REPLACE INTO config VALUES (?,?)", ("session " + str(len(done)), json.dumps(env)))
        count, started = len(done), time.perf_counter()
        for _, group in itertools.groupby(remaining, key=lambda k: k[:2]):
            keys = list(group)
            for offset in range(0, len(keys), batch_size):
                batch = [job(study, k) for k in keys[offset:offset + batch_size]]
                rows = infer_batch(study, generator, batch)
                with db:
                    db.executemany("INSERT OR IGNORE INTO observations VALUES (?,?,?,?)",
                                   [(r["condition"], r["method"], r["idx"], json.dumps(r, ensure_ascii=False))
                                    for r in rows])
                count += len(rows)
                if offset % (10 * batch_size) == 0:
                    rate = (count - len(done)) / (time.perf_counter() - started)
                    print(f"{count} committed ({rate:.2f}/s); {rows[-1]['condition']}, {rows[-1]['method']}",
                          flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--model", choices=sorted(MODELS), required=True)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    run(args.db, args.model, args.batch, args.limit)
