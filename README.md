# Policy knowledge graphs for healthcare access control

Code, prompts and model outputs for the article

> Gulser Oz and Fesih Keskin. *Policy Knowledge Graphs for Language Model Assistance in Healthcare Access Control.*
> Submitted to the International Journal of Intelligent Systems.

A language model only interprets the access request. A typed policy knowledge graph and a deterministic
three-valued evaluator decide it (Permit, Deny or InsufficientPolicyEvidence) and return a response contract with
the decisive rules, predicate values and citations. The repository contains the evaluator, the benchmark
construction, all prompts, the Colab notebooks used for the model runs, every raw model output, and the scripts that
rescore those outputs and produce the tables in the article.

## Quick start (no GPU)

Python 3.10 or newer.

```bash
pip install -r requirements.txt
python test_revision.py
python test_protocol2.py
python test_reasoning.py
python verify_records.py
```

`verify_records.py` takes about ten seconds. It checks all 30,240 released model outputs. For each output, it
rebuilds the prompt from the study definition and compares it with the stored prompt. It then rescores the stored
raw model text and recomputes the decision tables.

## What is where

| Path | Contents |
|---|---|
| `policy.py` | The ABAC Lab healthcare policy (embedded), the policy knowledge graph (47 nodes, 73 edges), the three-valued evaluator and the response contract |
| `study.py` | The 1,008 requests, the 1,412 single-deletion cases, gold labels and traces, counterfactual scoring |
| `audit.py` | Structured audit. It compares the evaluator with an independent reference and with the native ABAC Lab engine, and runs the counterfactual policy search. It writes `results/` |
| `protocol2.py`, `report2.py` | Main model study: tasks, prompts, scoring, resumable runner, export and statistics (Qwen2.5-3B and Qwen2.5-14B) |
| `reasoning.py`, `reasoning_report.py` | Full-policy baseline with a rule-by-rule analysis written before the decision (Table 8) |
| `inference.py`, `report.py`, `archived_prompts.py` | Preliminary run and shared scoring; replay of the prompts of the original submission |
| `manuscript_results.py`, `make_p2_tables.py` | LaTeX tables and Figure 1 of the article |
| `Colab_evaluation_v2.ipynb`, `Colab_reasoning.ipynb` | Notebooks for the model runs (built by `make_notebook2.py` and `make_notebook_reasoning.py`) |
| `Colab_evaluation.ipynb` | Notebook of the preliminary run |
| `results/` | Structured audit outputs; `results/language_results/` holds the preliminary run |
| `protocol2_results/` | All 26,208 main-study outputs (13,104 per model) with prompts, raw text and scores, plus summary tables |
| `reasoning_results/` | All 4,032 reasoning-first outputs, plus summary tables |
| `original_submission_results/` | Aggregate tables of the original submission, kept for the reviewer supplement |

Each output record stores the exact system and user prompts, the prefill, the raw continuation, the parsed fields,
the gold label and trace, and the score. `manifest.json` in each results folder records the model revisions, package
versions, decoding settings, SHA-256 hashes of the source files and the GPU and batch size of each session.

## Reproducing the tables

```bash
python audit.py                      # structured results in results/ (fetches the pinned ABAC Lab sources once)
python manuscript_results.py         # Tables 3-5 and Figure 1 in tables/
python make_p2_tables.py --results protocol2_results --out tables   # Tables 6, 7 and 9-11, B1 and B2
```

`reasoning_results/p2_reasoning.tex` is Table 8. If `audit.py` reports a certificate error on macOS, run the
`Install Certificates.command` that ships with the python.org installer, or set `SSL_CERT_FILE=$(python3 -m certifi)`.

## Rerunning the models

The model runs used Google Colab with NVIDIA A100 GPUs, greedy half-precision decoding and pinned model revisions:

| Model | Revision |
|---|---|
| Qwen/Qwen2.5-3B-Instruct | `aa8e72537993ba99e69dfaafa59ed015b17504d1` |
| Qwen/Qwen2.5-14B-Instruct | `cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8` |

1. Open `Colab_evaluation_v2.ipynb` in Colab with an A100 runtime and run all cells. The 14B model needs at least
   40 GB of GPU memory. The notebook writes resumable SQLite checkpoints (`qwen3b.sqlite`, `qwen14b.sqlite`) to
   `MyDrive/ABAC_KG_revision_v3`. Rerun it to resume after a disconnect. At the end it downloads the exported
   `protocol2_results`.
2. For the reasoning-first baseline, put `protocol2_results/` in the same Drive folder and run `Colab_reasoning.ipynb`.

Both notebooks contain the Python sources in this repository. After editing a source file, rebuild the notebooks with
`python make_notebook2.py` and `python make_notebook_reasoning.py`. The tests fail if a notebook's embedded sources
are out of date. To export from your own checkpoints:

```bash
python report2.py --db 3B=qwen3b.sqlite --db 14B=qwen14b.sqlite --out protocol2_results
python reasoning_report.py --db 3B=qwen3b_reasoning.sqlite --db 14B=qwen14b_reasoning.sqlite \
    --protocol2 protocol2_results --out reasoning_results
```

The SQLite checkpoints are not included. Every output they contain is in the released `*_records.jsonl.gz` files.

## Source policy

The healthcare policy comes from ABAC Lab (https://github.com/ABAC-Lab-Admin/ABAC-Lab), commit
`3539fc9cc153f6084f9590f0aa08dca00d105fe2`. `policy.py` embeds its text, and `audit.py` checks the embedded statements
against the files at that commit. The policy remains the work of its original authors. The license of this repository
covers the code and outputs written for this study.

## License

MIT; see `LICENSE`.
