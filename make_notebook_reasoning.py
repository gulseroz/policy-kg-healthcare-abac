"""Write Colab_reasoning.ipynb with the sources embedded (run again after editing any source)."""
import base64
import io
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).parent
SOURCES = ("policy.py", "study.py", "archived_prompts.py", "inference.py", "report.py", "protocol2.py",
           "report2.py", "reasoning.py", "reasoning_report.py")


def md(text):
    return dict(cell_type="markdown", metadata={}, source=text.strip("\n").splitlines(True))


def code(text):
    return dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=text.strip("\n").splitlines(True))


def build():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in SOURCES:
            archive.writestr(name, (ROOT/name).read_text("utf8"))
    encoded = base64.b64encode(buffer.getvalue()).decode()
    old = json.loads((ROOT/"Colab_evaluation_v2.ipynb").read_text("utf8"))
    run_step = next("".join(c["source"]) for c in old["cells"] if "def run_step(" in "".join(c["source"]))
    cells = [
        md("""
# Full-policy baseline with reasoning first (supplement to protocol 2)
Runs the full-policy baseline again with Qwen2.5-3B-Instruct and Qwen2.5-14B-Instruct on the 1,008 standard and
1,008 adversarial questions (2,016 outputs per model). The prompt, evidence and models are those of protocol 2,
but the answer starts with a `reasoning` field: the model analyzes each relevant rule before it gives the decision.

The protocol-2 checkpoints are not touched. This run writes `qwen3b_reasoning.sqlite` and
`qwen14b_reasoning.sqlite` to the same Drive folder.

**Runtime:** select **Runtime > Change runtime type > A100 GPU**. Expect roughly 1-2 hours for 3B and
4-6 hours for 14B, because each answer is several hundred tokens long. Each batch is saved to Google Drive,
so after a disconnect run all cells again and the run resumes where it stopped.
"""),
        code("""
from google.colab import drive
drive.mount('/content/drive')
from pathlib import Path
run_dir = Path('/content/drive/MyDrive/ABAC_KG_revision_v3')
run_dir.mkdir(parents=True, exist_ok=True)
work = Path('/content/abac_kg_reasoning')
work.mkdir(exist_ok=True)
"""),
        md("## Install the pinned evaluation dependencies"),
        code(run_step),
        md("## Restore the evaluation code\nThe embedded archive expands into the nine Python files used by the run."),
        code(f"""
import base64, io, zipfile
source_archive = '{encoded}'
with zipfile.ZipFile(io.BytesIO(base64.b64decode(source_archive))) as src:
    src.extractall(work)
print(sorted(p.name for p in work.glob('*.py')))
"""),
        md("""
## Quick check (optional)
Runs 16 outputs of the 14B model into its real checkpoint, so nothing is wasted, and prints one answer so you can
see that the reasoning comes before the decision. Check the output rate it prints.
"""),
        code("""
import torch, sqlite3, json
memory = torch.cuda.get_device_properties(0).total_memory / 2**30 if torch.cuda.is_available() else 0
batch14 = '8' if memory >= 70 else '4'
print(torch.cuda.get_device_name(0) if memory else 'no GPU', f'{memory:.0f} GB; 14B batch size {batch14}')
run_step([sys.executable, '-u', str(work/'reasoning.py'), '--db', str(run_dir/'qwen14b_reasoning.sqlite'),
          '--model', '14B', '--batch', batch14, '--limit', '16'])
with sqlite3.connect(run_dir/'qwen14b_reasoning.sqlite') as db:
    sample = json.loads(db.execute('SELECT payload FROM observations LIMIT 1').fetchone()[0])
print(sample['question']); print(sample['raw'][:1500]); print('status:', sample['status'], '| decision:', sample['decision'])
"""),
        md("## Run or resume Qwen2.5-3B"),
        code("""
run_step([sys.executable, '-u', str(work/'reasoning.py'), '--db', str(run_dir/'qwen3b_reasoning.sqlite'),
          '--model', '3B', '--batch', '8'])
"""),
        md("## Run or resume Qwen2.5-14B"),
        code("""
run_step([sys.executable, '-u', str(work/'reasoning.py'), '--db', str(run_dir/'qwen14b_reasoning.sqlite'),
          '--model', '14B', '--batch', batch14])
"""),
        md("""
## Export results
Rescores every stored output, rejects incomplete checkpoints, compares the run with the protocol-2 parser and
full-policy results (read from `protocol2_results` in the same Drive folder), and downloads
**reasoning_results.zip**. Place the ZIP in the project folder. Export can run on a CPU runtime.
"""),
        code("""
import shutil
out = run_dir/'reasoning_results'
args = [sys.executable, '-u', str(work/'reasoning_report.py'), '--db', '3B='+str(run_dir/'qwen3b_reasoning.sqlite'),
        '--db', '14B='+str(run_dir/'qwen14b_reasoning.sqlite'), '--out', str(out)]
if (run_dir/'protocol2_results'/'protocol2_records.jsonl.gz').is_file():
    args += ['--protocol2', str(run_dir/'protocol2_results')]
else:
    print('protocol2_results not found in Drive: exporting without the comparison rows')
run_step(args)
archive = shutil.make_archive(str(run_dir/'reasoning_results'), 'zip', out)
print(archive)
from google.colab import files
files.download(archive)
"""),
    ]
    book = dict(cells=cells, metadata=dict(accelerator="GPU", colab=dict(provenance=[], gpuType="A100"),
                kernelspec=dict(name="python3", display_name="Python 3"), language_info=dict(name="python")),
                nbformat=4, nbformat_minor=0)
    (ROOT/"Colab_reasoning.ipynb").write_text(json.dumps(book, indent=1, ensure_ascii=False)+"\n", encoding="utf8")


if __name__ == "__main__":
    build()
