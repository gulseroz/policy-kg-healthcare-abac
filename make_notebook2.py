"""Write Colab_evaluation_v2.ipynb with the protocol-2 sources embedded (run after editing any source)."""
import base64
import io
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).parent
SOURCES = ("policy.py", "study.py", "archived_prompts.py", "inference.py", "report.py", "protocol2.py", "report2.py")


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
    launcher = (ROOT/"Colab_evaluation.ipynb")
    old = json.loads(launcher.read_text("utf8"))
    run_step = next("".join(c["source"]) for c in old["cells"] if "def run_step(" in "".join(c["source"]))
    run_step = run_step.replace("Change runtime type > T4 GPU", "Change runtime type > A100 GPU").replace(
        "Remount the same Drive to resume from qwen.sqlite.", "Remount the same Drive to resume from the checkpoint.")
    cells = [
        md("""
# Healthcare access-control revision, protocol 2
Runs Qwen2.5-3B-Instruct and Qwen2.5-14B-Instruct on the same 13,104 tasks each:
five decision routes on 1,008 standard and 1,008 adversarial questions, the parser and full-policy routes
on 1,008 paraphrased questions, and 1,008 counterfactual proposals whose edits exclude the requested action.
Every answer starts from a prefilled `{` so outputs are JSON objects.

**Runtime:** select **Runtime > Change runtime type > A100 GPU** (14B in fp16 needs 40 GB or more).
Expect roughly 1-2 hours for 3B and 4-6 hours for 14B. Each batch is saved to Google Drive, so after a disconnect
run all cells again and the run resumes. The progress lines print the output rate, so check it after a few minutes.
"""),
        code("""
from google.colab import drive
drive.mount('/content/drive')
from pathlib import Path
run_dir = Path('/content/drive/MyDrive/ABAC_KG_revision_v3')
run_dir.mkdir(parents=True, exist_ok=True)
work = Path('/content/abac_kg_revision_v3')
work.mkdir(exist_ok=True)
"""),
        md("## Install the pinned evaluation dependencies"),
        code(run_step),
        md("## Restore the evaluation code\nThe embedded archive expands into the seven Python files used by the run."),
        code(f"""
import base64, io, zipfile
source_archive = '{encoded}'
with zipfile.ZipFile(io.BytesIO(base64.b64decode(source_archive))) as src:
    src.extractall(work)
print(sorted(p.name for p in work.glob('*.py')))
"""),
        md("""
## Quick check (optional)
Runs 64 outputs of the 14B model into its real checkpoint, so nothing is wasted. It confirms the model loads
on this GPU and prints the output rate. The first tasks are the short parser prompts, so later stages are slower.
"""),
        code("""
import torch
memory = torch.cuda.get_device_properties(0).total_memory / 2**30 if torch.cuda.is_available() else 0
batch14 = '8' if memory >= 70 else '4'
print(torch.cuda.get_device_name(0) if memory else 'no GPU', f'{memory:.0f} GB; 14B batch size {batch14}')
run_step([sys.executable, '-u', str(work/'protocol2.py'), '--db', str(run_dir/'qwen14b.sqlite'),
          '--model', '14B', '--batch', batch14, '--limit', '64'])
"""),
        md("## Run or resume Qwen2.5-3B"),
        code("""
run_step([sys.executable, '-u', str(work/'protocol2.py'), '--db', str(run_dir/'qwen3b.sqlite'),
          '--model', '3B', '--batch', '8'])
"""),
        md("## Run or resume Qwen2.5-14B"),
        code("""
run_step([sys.executable, '-u', str(work/'protocol2.py'), '--db', str(run_dir/'qwen14b.sqlite'),
          '--model', '14B', '--batch', batch14])
"""),
        md("""
## Export results
Rescores every stored output from its raw text, rejects incomplete checkpoints, and downloads
**protocol2_results.zip**. Place the ZIP in the project folder. Export can run on a CPU runtime.
"""),
        code("""
import shutil
out = run_dir/'protocol2_results'
run_step([sys.executable, '-u', str(work/'report2.py'), '--db', '3B='+str(run_dir/'qwen3b.sqlite'),
          '--db', '14B='+str(run_dir/'qwen14b.sqlite'), '--out', str(out)])
archive = shutil.make_archive(str(run_dir/'protocol2_results'), 'zip', out)
print(archive)
from google.colab import files
files.download(archive)
"""),
    ]
    book = dict(cells=cells, metadata=dict(accelerator="GPU", colab=dict(provenance=[], gpuType="A100"),
                kernelspec=dict(name="python3", display_name="Python 3"), language_info=dict(name="python")),
                nbformat=4, nbformat_minor=0)
    (ROOT/"Colab_evaluation_v2.ipynb").write_text(json.dumps(book, indent=1, ensure_ascii=False)+"\n", encoding="utf8")


if __name__ == "__main__":
    build()
