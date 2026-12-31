"""Creates and executes the walkthrough notebook. It reads saved results, so it runs in seconds."""
import nbformat as nbf
from nbclient import NotebookClient

from common import ROOT

M, C = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
fig = lambda n: C(f"Image('figures/{n}.png', width=750)")
cells = [
    M("# Human vs. AI-Generated Text Detection\nHADIQA 23K-8047 · KASHAF 25K-7622 · ALIZA 25K-7629 - FAST NUCES\n\n"
      "This notebook walks through the four phases of the proposal. Heavy training lives in `src/`; the cells below load "
      "the saved data, models and results. To retrain everything, run `python run_all.py`."),
    C("import sys, json\nsys.path.insert(0, 'src')\nimport pandas as pd\nfrom IPython.display import Image\n"
      "from common import load_json, PROC\npd.options.display.float_format = '{:.4f}'.format\n"
      "E = load_json('evaluation.json')"),
    M("## Phase 1 - Data preparation and exploration"),
    C("load_json('data_summary.json')"),
    C("hw = pd.read_parquet(PROC / 'hwai.parquet')\nhw.groupby(['split', 'label']).words.describe()"),
    C("for lab, name in ((0, 'HUMAN'), (1, 'AI')):\n    print(name, '-', hw[hw.label == lab].text.iloc[5][:400], '...\\n')"),
    fig("fig1_length"),
    M("**Is length alone enough?** Logistic Regression on word count only, as a shortcut check:"),
    C("pd.Series(E['length_only'])"),
    M("## Phase 2 - TF-IDF with Logistic Regression and SVM\n3-fold cross-validation grouped by topic; the vectoriser is refitted inside each fold."),
    C("pd.read_csv('results/cv_results.csv').sort_values('mean', ascending=False).head(10)"),
    fig("fig2_cv"), C("load_json('classical_training.json')"), fig("fig8_features"),
    M("## Phase 3 - DistilBERT fine-tuning"),
    C("T = load_json('distilbert_training.json')\nprint({k: v for k, v in T.items() if k != 'history'})\npd.DataFrame(T['history'])"),
    fig("fig3_training"),
    M("## Phase 4 - Evaluation\nPositive class = AI-generated."),
    C("pd.DataFrame(E['test']).T.drop(columns=['acc_ci95']).astype(float)"),
    fig("fig4_confusion"),
    M("### Are the differences real? (exact McNemar test)"), C("pd.DataFrame(E['mcnemar'])"),
    M("### Shorter inputs"), fig("fig7_length_robustness"),
    M("## Novelty - cross-domain generalisation (no retraining)"),
    C("pd.DataFrame(E['external_overall'])[['model','dataset','n','accuracy','precision','recall','f1','fpr','roc_auc']]"),
    fig("fig5_cross_domain"), fig("fig6_generators"),
    M("## Misclassified examples"),
    C("bad = pd.read_csv('results/misclassified_test.csv')\nprint(E['errors'])\npd.set_option('display.max_colwidth', 160)\n"
      "bad[['label','n_wrong','words','text']].head(8)"),
    M("## Try it"),
    C("from predict import NAMES, ai_scores, threshold\nfrom common import normalise\n"
      "t = normalise(hw[hw.split == 'test'].text.iloc[0])\nprint(t[:300], '...')\n"
      "for m, n in NAMES.items():\n    s = ai_scores(m, [t])[0]\n    print(f\"{n:18s} {'AI' if s >= threshold(m) else 'Human'}  score={s:.3f}\")"),
]
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
NotebookClient(nb, timeout=300, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}}).execute()
nbf.write(nb, ROOT / "NLP_Project.ipynb")
print("notebook executed without errors")
