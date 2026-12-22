"""Run resumable Qwen experiments. Each SQLite transaction commits a whole inference batch."""
import argparse
import hashlib
import importlib.metadata
import json
import platform
import sqlite3
from pathlib import Path

import archived_prompts as legacy
import policy as p
from study import Study, FIELDS, LABELS, MODEL, MODEL_REV, I, ABAC_REV, triple, parse_output, score_cf

METHODS = ("Parser","Vanilla","Text RAG","KG RAG","Full policy")
REPLAYS = ("Archived vanilla","Archived KG")
CONDITIONS = ("standard","adversarial")
SEMANTICS = ("A rule is relevant when its action and resource type can match. A false predicate defeats "
             "that rule even if another predicate is unknown. Return Permit if any rule succeeds. "
             "Otherwise return InsufficientPolicyEvidence if any relevant rule is unresolved because "
             "of missing facts. Otherwise return Deny. Use only the question and supplied facts. "
             "Never infer that an absent attribute has a favorable value.")
OUTPUT = ("Return a JSON object with decision (Permit, Deny or InsufficientPolicyEvidence), explanation "
          "(one sentence), cited_rules (rule IDs), cited_attributes (qualified attribute names), and "
          "citations (supplied evidence IDs). Use arrays of strings and [] for no evidence.")
VERSIONS = {"transformers":"4.51.3","accelerate":"1.6.0","pydantic":"2.12.4","networkx":"3.4.2"}


def manifest():
    root = Path(__file__).parent
    files = {n: hashlib.sha256((root/n).read_bytes().replace(b"\r\n",b"\n")).hexdigest()
             for n in ("study.py","policy.py","archived_prompts.py","inference.py")}
    return dict(model=MODEL, revision=MODEL_REV, upstream=ABAC_REV, decoding="greedy-fp16",
                source_sha256=files, versions=VERSIONS, protocol=1)


def tasks(study):
    for condition in CONDITIONS:
        for method in METHODS + REPLAYS:
            for idx, item in enumerate(study.items):
                if method in REPLAYS and idx >= 300:
                    break
                yield condition, method, idx
    for idx in range(200):
        yield "counterfactual", "Full policy CF", idx


def job(study, key):
    condition, method, idx = key
    item = study.items[idx]
    request = item["request"]
    question = p.render_question_from_request(request)
    if condition == "adversarial":
        question = p.make_adversarial_question(question, idx)
    expected = triple(request)
    gold, gold_rules, gold_attrs = study.expected(request)
    evidence = study.evidence(question, "Full policy" if condition == "counterfactual" else method)
    if condition == "counterfactual":
        options = {path:study.cf._candidate_values(request,path) for path in study.cf.CANDIDATE_PATHS}
        system = ("Propose the smallest edit that changes the decision under this policy. " + SEMANTICS +
                  " Return only JSON with changes, an array of one or two objects with path and value. "
                  "Use distinct paths. For one edit use any listed value. For two edits use only the "
                  "first three values listed for each path. Use an empty array if no flip is found.")
        user = json.dumps(dict(request=request, rules_and_facts=evidence, allowed_edits=options))
        cap = 160
    elif method == "Parser":
        system, user, cap = legacy.parser(question, study.policy)
    elif method == "Archived KG":
        system, user, cap = legacy.legacy_kg(question, study.old_rules)
    elif method == "Archived vanilla":
        system, user, cap = legacy.vanilla(question)
    else:
        system = "You are evaluating a healthcare access-control request. " + SEMANTICS + " " + OUTPUT
        if method == "Text RAG":
            context = "\n".join(study.fact_text(e) for e in evidence)
        else:
            context = json.dumps(evidence, ensure_ascii=False)
        user = question if method == "Vanilla" else question + "\nEvidence:\n" + context
        cap = 260
    return dict(condition=condition, method=method, idx=idx, case=item["name"], question=question,
                expected=expected, request=request, gold=gold, gold_rules=gold_rules, gold_attrs=gold_attrs,
                supplied_ids=[x["id"] for x in evidence], system=system, user=user, limit=cap)


def interpret(study, row, raw, error=None):
    data, status = parse_output(raw)
    if error:
        status = "runtime failure"
    row.update(raw=raw, error=error, status=status, decision=I, cited_rules=[], cited_attributes=[],
               citations=[], extracted={}, contract=None)
    if row["condition"] == "counterfactual":
        row["changes"] = data.get("changes")
        cf_status, minimal, size = score_cf(study,row["request"],row["changes"])
        row.update(cf_status=cf_status if status == "valid" else status, minimal=minimal, size=size)
    elif row["method"] == "Parser":
        row["extracted"] = {k:data.get(k) for k in FIELDS} if status == "valid" else {}
        if status != "valid":
            return row
        if set(data) != set(FIELDS):
            row["status"] = "invalid schema"
        elif any(v is None for v in data.values()):
            row["status"] = "missing field"
        elif not all(isinstance(data[k],str) and data[k] in domain for k,domain in zip(
                FIELDS,(study.policy.users,study.policy.resources,study.builder.ACTIONS))):
            row["status"] = "invalid field"
        else:
            req = study.factory.make(*[data[k] for k in FIELDS])
            contract, ok, attrs = study.checked_contract(req)
            if not ok:
                raise AssertionError("Contract validation failed")
            row.update(decision=contract["decision"], contract=contract, cited_rules=contract["decisive_rules"],
                       cited_attributes=attrs, citations=contract["citations"],
                       supplied_ids=[e["id"] for e in study.rules])
    elif status == "valid":
        decision = data.get("decision")
        if decision not in LABELS:
            row["status"] = "missing decision" if decision is None else "invalid decision"
        else:
            row.update(status="explicit insufficient" if decision == I else "valid", decision=decision)
        for k in ("cited_rules","cited_attributes","citations"):
            values = data.get(k,[])
            if isinstance(values,list):
                row[k] = [v for v in values if isinstance(v,str)]
        row["explanation"] = data.get("explanation")
    return row


class Generator:
    def __init__(self):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        if not torch.cuda.is_available():
            raise RuntimeError("Select a GPU runtime for this notebook.")
        for name, version in VERSIONS.items():
            if importlib.metadata.version(name) != version:
                raise RuntimeError(f"Install the pinned dependencies before inference: {name}=={version}")
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL,revision=MODEL_REV,padding_side="left")
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(MODEL, revision=MODEL_REV,
                    torch_dtype=torch.float16, device_map={"":"cuda:0"}).eval()

    def generate(self, batch):
        tokenizer, torch = self.tokenizer, self.torch
        prompts = [tokenizer.apply_chat_template([{"role":"system","content":r["system"]},
                   {"role":"user","content":r["user"]}], tokenize=False,add_generation_prompt=True) for r in batch]
        ids = tokenizer(prompts,return_tensors="pt",padding=True,add_special_tokens=False).to("cuda")
        cap = batch[0]["limit"]
        if not all(r["limit"] == cap for r in batch):
            raise ValueError("Batch mixes decoding limits")
        if ids.input_ids.shape[1] + cap > self.model.config.max_position_embeddings:
            raise ValueError("Prompt exceeds model context")
        with torch.inference_mode():
            out = self.model.generate(**ids, max_new_tokens=cap,do_sample=False,pad_token_id=tokenizer.eos_token_id)
        return tokenizer.batch_decode(out[:,ids.input_ids.shape[1]:],skip_special_tokens=True)


def infer_batch(study, generator, batch):
    try:
        texts = generator.generate(batch)
    except generator.torch.OutOfMemoryError:
        if len(batch) == 1:
            raise
    except (RuntimeError, ValueError) as exc:
        if len(batch) == 1:
            # Device failures are infrastructure interruptions. Resume the unfinished work on a healthy GPU.
            if "cuda" in str(exc).lower() or "device" in str(exc).lower():
                raise
            return [interpret(study,batch[0],"",f"{type(exc).__name__}: {exc}")]
    else:
        if len(batch) != len(texts):
            raise RuntimeError("Incomplete generation batch")
        return [interpret(study,r,t) for r,t in zip(batch,texts)]
    generator.torch.cuda.empty_cache()
    middle = len(batch)//2
    return infer_batch(study,generator,batch[:middle]) + infer_batch(study,generator,batch[middle:])


def database(path):
    path.parent.mkdir(parents=True,exist_ok=True)
    db = sqlite3.connect(path,timeout=60)
    db.execute("CREATE TABLE IF NOT EXISTS config (key TEXT PRIMARY KEY, value TEXT)")
    db.execute("CREATE TABLE IF NOT EXISTS observations (condition TEXT, method TEXT, idx INTEGER, payload TEXT, PRIMARY KEY(condition,method,idx))")
    config = json.dumps(manifest(),sort_keys=True)
    with db:
        db.execute("INSERT OR IGNORE INTO config VALUES ('protocol',?)",(config,))
    if db.execute("SELECT value FROM config WHERE key='protocol'").fetchone()[0] != config:
        raise RuntimeError("Checkpoint belongs to a different protocol. Use a separate database.")
    return db


def run(path, batch_size, limit=None):
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    study = Study()
    with database(path) as db:
        done = set(db.execute("SELECT condition,method,idx FROM observations"))
        remaining = [k for k in tasks(study) if k not in done][:limit]
        print(f"{len(done)} completed, {len(remaining)} scheduled",flush=True)
        if not remaining:
            return
        generator = Generator()
        env = dict(python=platform.python_version(),gpu=generator.torch.cuda.get_device_name(),torch=generator.torch.__version__, batch=batch_size)
        with db:
            db.execute("INSERT OR REPLACE INTO config VALUES (?,?)",("session "+str(len(done)),json.dumps(env)))
        from itertools import groupby
        count = len(done)
        for _, group in groupby(remaining,key=lambda k:k[:2]):
            keys = list(group)
            for offset in range(0,len(keys),batch_size):
                batch = [job(study,k) for k in keys[offset:offset+batch_size]]
                rows = infer_batch(study,generator,batch)
                with db:
                    db.executemany("INSERT OR IGNORE INTO observations VALUES (?,?,?,?)",
                                   [(r["condition"],r["method"],r["idx"],json.dumps(r,ensure_ascii=False)) for r in rows])
                count += len(rows)
                if offset % (10*batch_size) == 0:
                    print(f"{count} committed; {rows[-1]['condition']}, {rows[-1]['method']}",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db",type=Path,required=True)
    parser.add_argument("--batch",type=int,default=8)
    parser.add_argument("--limit",type=int)
    args = parser.parse_args()
    run(args.db,args.batch,args.limit)

