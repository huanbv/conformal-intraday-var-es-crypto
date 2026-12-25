"""Build the Kaggle notebook of the IJF study. Output: kaggle/IJF_Walkforward_Kaggle.ipynb"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODE, OUT = ROOT / "code", ROOT / "kaggle"
OUT.mkdir(exist_ok=True)


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.strip("\n").splitlines(keepends=True)}


def writefile(name):
    return code(f"%%writefile /kaggle/working/code/{name}\n" + (CODE / name).read_text(encoding="utf-8"))


cells = [
    md("""
# IJF – walk-forward base forecasts

Downloads the 1-minute Binance archive (January 2021 to September 2026, no live data) and produces yearly walk-forward forecasts of log realized variance
(HAR, LightGBM, GRU) and direct return quantiles for test years 2023 to 2026. Settings are fixed in advance.

**Settings:** Accelerator **GPU T4 x2**; Internet **On**. Run with **Save Version → Save & Run All (Commit)** once; download `ijf_results.zip` from Output.
"""),
    code("""
import os, shutil, torch
W = '/kaggle/working'
for d in ('code', 'data', 'results'):
    os.makedirs(f'{W}/{d}', exist_ok=True)
print('GPU:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')
"""),
    writefile("download_history.py"), writefile("prepare_dataset.py"), writefile("models.py"), writefile("experiment.py"), writefile("walkforward.py"),
    md("## 1. Data"),
    code("!cd /kaggle/working/code && python download_history.py && python prepare_dataset.py"),
    md("## 2. Walk-forward forecasts"),
    code("!cd /kaggle/working/code && python walkforward.py"),
    md("## 3. Package the results"),
    code("""
shutil.make_archive('/kaggle/working/ijf_results', 'zip', '/kaggle/working/results')
print(sorted(os.listdir('/kaggle/working/results')))
"""),
]
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
(OUT / "IJF_Walkforward_Kaggle.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("written", OUT / "IJF_Walkforward_Kaggle.ipynb")
