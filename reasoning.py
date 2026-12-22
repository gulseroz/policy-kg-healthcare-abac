"""Reasoning variant of the full-policy baseline (supplement to protocol 2).

In protocol 2 every answer starts from a prefilled "{" and the decision is the first field, so the model
commits to a label before any analysis. Here the same full-policy prompt (all six rules and the facts for all
37 entities) asks the model to write its rule-by-rule analysis first: the answer is prefilled with
'{"reasoning": "' and the decision follows the reasoning. Everything else matches the protocol-2 full-policy
route: the same questions, evidence, semantics, models, pinned revisions and greedy fp16 decoding.

Protocol-2 sources are imported unchanged, so the main checkpoints and results are unaffected. Each model
writes to its own checkpoint (e.g. qwen14b_reasoning.sqlite), whose manifest names this protocol.

  python reasoning.py --db qwen14b_reasoning.sqlite --model 14B --batch 4
"""
import argparse
import hashlib
import itertools
import json
import platform
import sqlite3
import time
from pathlib import Path

import inference as v1
import protocol2 as q
from study import Study, parse_output

METHOD = "Full policy reasoning"
CONDITIONS = ("standard", "adversarial")
PREFILL = '{"reasoning": "'
LIMIT = 1024
OUTPUT = ("Before deciding, analyze the request in the reasoning field: name each rule whose action and resource "
          "type match the request, evaluate each of its predicates as true, false or unknown from the supplied facts, "
          "and state whether the rule succeeds, fails or is unresolved. Then apply the rules above. Return a JSON "
          "object whose first field is reasoning (one string, without line breaks or double quotes), followed by "
          "decision (Permit, Deny or InsufficientPolicyEvidence), explanation (one sentence), cited_rules (rule IDs), "
          "cited_attributes (qualified attribute names), and citations (supplied evidence IDs). Use arrays of strings "
          "and [] for no evidence.")
SYSTEM = "You are evaluating a healthcare access-control request. " + v1.SEMANTICS + " " + OUTPUT


def manifest(model_key):
    out = q.manifest(model_key)
    root = Path(__file__).parent
    out.update(protocol="2-reasoning", method=METHOD, prefill=PREFILL, max_new_tokens=LIMIT,
               reasoning_sha256=hashlib.sha256((root/"reasoning.py").read_bytes().replace(b"\r\n", b"\n")).hexdigest())
    return out


def tasks(study):
    for condition in CONDITIONS:
        for idx in range(len(study.items)):
            yield condition, METHOD, idx


def job(study, key):
    condition, method, idx = key
    if method != METHOD:
        raise ValueError(method)
    row = q.job(study, (condition, "Full policy", idx))  # same question, evidence and user message
    row.update(method=METHOD, system=SYSTEM, prefill=PREFILL, limit=LIMIT)
    return row


def repair(raw):
    """Format-only repair for reasoning text that breaks JSON (unescaped quotes or line breaks).

    The reasoning string is cut out, and the object from the "decision" key onwards is parsed on its own.
    Returns the parsed fields or None. No label is ever inferred from the free text."""
    start = raw.find('"decision"')
    end = raw.rfind("}")
    if start < 0 or end < start:
        return None
    try:
        data = json.loads("{" + raw[start:end + 1])
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def interpret(study, row, continuation, error=None, seconds=None):
    """Score one output with the protocol-2 field scoring. The stored raw text includes the prefill."""
    raw = row["prefill"] + continuation if not error else continuation
    data, status = parse_output(raw)
    repaired = False
    if not error and status != "valid":
        data = repair(raw)
        repaired = data is not None
    text = json.dumps(data) if (status == "valid" or repaired) and not error else raw
    out = v1.interpret(study, row, text, error)
    reasoning = data.get("reasoning") if isinstance(data, dict) else None
    out.update(raw=raw, format_repair=repaired, reasoning=reasoning if isinstance(reasoning, str) else None,
               truncated=not error and not raw.rstrip().endswith("}"),
               continuation=continuation, seconds=seconds)
    return out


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


def run(path, model_key, batch_size, limit=None, generator_class=None):
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    study = Study()
    with database(path, model_key) as db:
        done = set(db.execute("SELECT condition,method,idx FROM observations"))
        remaining = [k for k in tasks(study) if k not in done][:limit]
        print(f"{model_key} reasoning: {len(done)} completed, {len(remaining)} scheduled", flush=True)
        if not remaining:
            return
        generator = (generator_class or q.Generator)(model_key)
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
                    print(f"{count}/{2 * len(study.items)} committed ({rate:.2f}/s); {rows[-1]['condition']}",
                          flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--model", choices=sorted(q.MODELS), required=True)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    run(args.db, args.model, args.batch, args.limit)
