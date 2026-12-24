"""Run the original analysis scripts with python run_all.py.

Use a separate checkout because these scripts write to the archived data,
results and figures directories. The LaTeX report is distributed as a PDF.
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent
DOWNLOAD = """
from huggingface_hub import hf_hub_download
for f in ['test.csv', 'test_ood_set_gpt.csv', 'test_ood_set_gpt_para.csv', 'README.md']:
    hf_hub_download('yaful/MAGE', f, repo_type='dataset', local_dir='data/raw')
"""
STEPS = ["01_prepare_data.py", "02_features.py", "03_phylogeny.py", "03b_no_human.py", "04_mixtures.py", "05_nmf.py",
         "06_projections.py", "07_supervised.py", "08_robustness.py"]

if __name__ == "__main__":
    if not (HERE / "data" / "raw" / "test.csv").exists():
        subprocess.run([sys.executable, "-c", DOWNLOAD], cwd=HERE, check=True)
    for s in STEPS:
        print(f"=== {s}", flush=True)
        subprocess.run([sys.executable, str(HERE / "src" / s)], cwd=HERE / "src", check=True)
