# Human vs. AI-Generated Text Detection

NLP course project, Department of Artificial Intelligence, FAST NUCES.

Hadiqa (23K-8047), Kashaf (25K-7622), Aliza (25K-7629)

We trained TF-IDF + Logistic Regression, TF-IDF + SVM and DistilBERT on HWAI (Wikipedia / ChatGPT articles). Then we tested them on HC3 and RAID without retraining, to see if they still work on other kinds of text.

## Results

| Model | HWAI test | HC3 | RAID |
|---|---|---|---|
| TF-IDF + Logistic Regression | 98.94% | 82.2% | 66.3% |
| TF-IDF + SVM | 98.91% | 82.5% | 66.9% |
| DistilBERT | 99.39% | 91.5% | 70.0% |

![Accuracy by domain](figures/fig5_cross_domain.png)

## What's in the repo

- `NLP_Project.ipynb`: walkthrough with outputs, start here
- `report/`: full report
- `src/`: code
- `results/`: metrics and predictions
- `figures/`: charts
- `models/`: trained models
- `data/processed/`: cleaned data

## Setup

You need Python 3.11 and [Git LFS](https://git-lfs.com). The DistilBERT weights and processed data are stored with LFS, so run `git lfs install` before cloning, or `git lfs pull` if you already cloned.

```
py -3.11 -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

## Try the detector

```
.venv\Scripts\python src\predict.py "Paste a paragraph here"
.venv\Scripts\python src\predict.py --file essay.txt
```

It works better with 50 words or more.

## Rebuild from scratch

1. Download the raw data:
   - `data/raw/hwai/`: unzip `HWAI-Dataset.zip` from https://github.com/aakash-dl/HWAI
   - `data/raw/hc3/all.jsonl`: https://huggingface.co/datasets/Hello-SimpleAI/HC3
   - `data/raw/raid/train_none.csv`: https://dataset.raid-bench.xyz/train_none.csv (800 MB)
2. Run `.venv\Scripts\python run_all.py` (about 25 minutes on an RTX 2060)

This also rebuilds the notebook and overwrites `report/NLP_Project_Report.docx`, so keep a copy if you edited it.

## Code walkthrough

`run_all.py` runs scripts 01 to 08 in order.

**`common.py`** has the paths, the random seed (42), the metrics, and `normalise()`. That function puts all three datasets in the same format (quotes, dashes, brackets, Markdown), so a model can't use formatting as a clue.

**`01_prepare_hwai.py`** removes texts under 5 words and duplicates (44,138 articles become 43,954). The dataset doesn't say which human and AI articles share a topic. We match them with TF-IDF similarity: two articles are a pair if each one is the other's closest match. Pairs always stay in the same split (80/10/10).

**`02_prepare_external.py`** samples the outside test sets, half human and half AI in every domain. HC3 gives 4,000 texts in 5 domains and RAID gives 7,040 in 8 domains from 11 generators. It also fixes the odd spacing in HC3's human answers ("do n't"), which would give them away.

**`03_train_classical.py`** tunes Logistic Regression and a linear SVM with 3-fold cross-validation, keeping topic pairs in the same fold. TF-IDF is fitted again inside each fold so nothing leaks from the validation part. Best settings: words and word pairs, C = 1000 for Logistic Regression and C = 100 for SVM.

**`04_train_distilbert.py`** fine-tunes DistilBERT (512 tokens, batch size 16, learning rate 2e-5, 3 epochs) and keeps the epoch with the best validation F1, which was the first. Texts of similar length go in the same batch to save time. If training stops, it continues from the last finished epoch.

**`05_evaluate.py`** does all the testing: HWAI test set, shortened texts, HC3 and RAID, confidence intervals, McNemar tests, a check using length only, and the list of mistakes.

**`06_figures.py`** draws the charts. **`07_build_notebook.py`** and **`08_build_report.py`** put the saved results into the notebook and report.

**`predict.py`** loads the models and scores text. The evaluation uses it too.

## Limitations

- DistilBERT was trained with one seed.
- Generators are from 2023 or earlier, and all texts are in English.
- The models are not reliable outside Wikipedia-style text, so a result is not proof of who wrote something.

## References

- Singh et al. (2024). Towards a large sized curated and annotated corpus for discriminating between human written and AI generated texts. *Natural Language Processing Journal*, 6, 100050. https://doi.org/10.1016/j.nlp.2023.100050
- Guo et al. (2023). How Close is ChatGPT to Human Experts? arXiv:2301.07597
- Dugan et al. (2024). RAID: A Shared Benchmark for Robust Evaluation of Machine-Generated Text Detectors. ACL 2024.
- Sanh et al. (2019). DistilBERT, a distilled version of BERT. arXiv:1910.01108
