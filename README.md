# Human vs. AI-Generated Text Detection

TF-IDF + Logistic Regression, TF-IDF + SVM and DistilBERT, trained on HWAI (Wikipedia / ChatGPT) and tested across domains on HC3 and RAID.

- `report/NLP_Project_Report.docx` (and `.pdf`): full report
- `NLP_Project.ipynb`: executed walkthrough
- `src/`: code, `results/`: metrics and predictions, `figures/`: charts, `models/`: trained models

## Try the detector
```
.venv\Scripts\python src\predict.py "Paste a paragraph here"
.venv\Scripts\python src\predict.py --file essay.txt
```

## Rebuild from scratch
1. `py -3.11 -m venv .venv` then `.venv\Scripts\pip install -r requirements.txt`
2. Put the data here:
   - `data/raw/hwai/` : unzip https://github.com/aakash-dl/HWAI (`HWAI-Dataset.zip`)
   - `data/raw/hc3/all.jsonl` : https://huggingface.co/datasets/Hello-SimpleAI/HC3
   - `data/raw/raid/train_none.csv` : https://dataset.raid-bench.xyz/train_none.csv (800 MB)
3. `.venv\Scripts\python run_all.py` (about 25 minutes on an RTX 2060)
