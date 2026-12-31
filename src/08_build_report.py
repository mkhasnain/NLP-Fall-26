"""Builds report/NLP_Project_Report.docx. Result numbers are read from results/*.json."""
import pandas as pd
from report_helpers import *

from common import FIGURES, RESULTS, ROOT, load_json

E, T, K, D = (load_json(f"{n}.json") for n in ("evaluation", "distilbert_training", "classical_training", "data_summary"))
X = pd.DataFrame(load_json("external_summary.json"))
N = {"logreg": "TF-IDF + LogReg", "svm": "TF-IDF + SVM", "distilbert": "DistilBERT"}
R, O = E["test"], {(o["model"], o["dataset"]): o for o in E["external_overall"]}
dom = pd.DataFrame(E["external"]).pivot(index=["dataset", "domain"], columns="model", values="accuracy")
gen = pd.DataFrame(E["generator"]).pivot(index="generator", columns="model", values="recall")
tr = pd.DataFrame(E["truncated"]).set_index(["model", "words"])
pc = lambda v, d=2: f"{100 * v:.{d}f}%"
err = {m: R[m]["fp"] + R[m]["fn"] for m in N}
mc = {(m["a"], m["b"]): m for m in E["mcnemar"]}
wins = int((dom.distilbert > dom[["logreg", "svm"]].max(axis=1)).sum())
ext = pd.DataFrame(E["external"])
book_fpr = ext[(ext.model == "distilbert") & (ext.domain == "books")].fpr.iloc[0]
chat = ["chatgpt", "gpt4", "llama-chat", "mistral-chat", "mpt-chat", "cohere-chat"]
base = ["gpt2", "gpt3", "mistral", "mpt", "cohere"]
assert sorted(chat + base) == sorted(gen.index)
s = D["split"]

# ---------- cover ----------
for _ in range(2): doc.add_paragraph()
p = doc.add_paragraph(); p.alignment = AL.CENTER
r = p.add_run("Human vs. AI-Generated Text Detection: A Classification Study on a Wikipedia\u2013ChatGPT Corpus"); r.font.size = Pt(23)
p = para("Final Project Report", AL.CENTER); p.runs[0].font.size = Pt(14); p.paragraph_format.space_after = Pt(26)
para("**Team Members:**", AL.CENTER)
for t in ("HADIQA 23K-8047", "KASHAF 25K-7622", "ALIZA 25K-7629"): para(f"**{t}**", AL.CENTER)
p = doc.add_paragraph(); p.alignment = AL.CENTER; p.paragraph_format.space_before = Pt(26); p.paragraph_format.space_after = Pt(26)
p.add_run().add_picture(str(ROOT / "report/logo.png"), width=Cm(6))
para("**Department of Artificial Intelligence**", AL.CENTER); para("**FAST NUCES**", AL.CENTER)
doc.add_page_break()
f = sec.footer.paragraphs[0]; f.alignment = AL.CENTER; field(f, "PAGE")

h1("Abstract")
para(f"We compare three detectors of AI-generated text on the HWAI corpus of Wikipedia articles and their ChatGPT counterparts: TF-IDF with Logistic Regression, TF-IDF with a linear Support Vector Machine (SVM), and a fine-tuned DistilBERT. On {R['svm']['n']:,} held-out articles they reach {pc(R['logreg']['accuracy'])}, {pc(R['svm']['accuracy'])} and {pc(R['distilbert']['accuracy'])} accuracy. We then test the same models, without retraining, on {int(X.human.sum() + X.ai.sum()):,} texts from two other corpora covering 13 domains and 11 generators. DistilBERT falls to {pc(O['distilbert','HC3']['accuracy'],1)} on HC3 and {pc(O['distilbert','RAID']['accuracy'],1)} on RAID; the TF-IDF models fall to about {O['svm','HC3']['accuracy']*100:.0f}% and {O['svm','RAID']['accuracy']*100:.0f}%. DistilBERT generalises better in {wins} of 13 domains, but no model is reliable outside its training domain. High accuracy on a single corpus is therefore weak evidence that a detector works in practice.")
h1("Contents")
p = doc.add_paragraph(); field(p, 'TOC \\o "1-1" \\h \\z \\u')
doc.add_page_break()

h1("1. Introduction")
para("Large language models such as ChatGPT, Gemini and Claude are now widely used in education, journalism and business. Their output is fluent enough that readers often cannot tell it from human writing, which raises concerns about academic integrity, authenticity and disinformation. Automatic detection is one proposed response.")
para("This project treats detection as binary classification (human or AI) and asks two questions. First, does a contextual transformer model outperform TF-IDF features with linear classifiers? Second, and more important in practice, does a detector trained on one corpus still work on text from other domains and other language models?")
h2("1.1 Objectives and where they are met")
table(["Objective from the proposal", "What was done", "Section"], [
    ["1. Reliable binary classification system", "Three trained models and a command-line demo", "4, 5"],
    ["2. Compare transformer and conventional models", "Same split, metrics, significance test and cost comparison", "5.1, 5.3"],
    ["3. Compare contextual embeddings with TF-IDF", "Accuracy, short-text robustness and feature analysis", "5.1, 5.4"],
    ["4. Thorough metrics", "Accuracy, precision, recall, F1, confusion matrix, ROC-AUC, confidence intervals", "5.1"],
    ["5. Generalisation to new domains and datasets", "13 domains and 11 generators, with no retraining", "6"],
    ["6. Drawbacks of existing detection methods", "Error analysis, shortcut checks and limitations", "7, 8, 9"]],
    [5.6, 8.2, 2.2], "Project objectives and the evidence for each", left=2)

h1("2. Related Work")
para("**Base paper.** Singh et al. (2024) introduced the HWAI corpus used here, pairing Wikipedia articles with ChatGPT-generated versions, and benchmarked conventional classifiers and a CNN on it. We extend that work with a transformer model and a cross-domain test. We do not compare our scores numerically with theirs, because we could not access the paper's full results tables while preparing this report and the data splits may differ.")
para("**Other corpora.** HC3 (Guo et al., 2023) contains human and ChatGPT answers to questions in several domains. RAID (Dugan et al., 2024) is a large benchmark covering many domains, generators and decoding settings. We use both only as unseen test data.")
para("**Models.** DistilBERT (Sanh et al., 2019) is a smaller, distilled version of BERT, which makes fine-tuning possible on a consumer GPU.")

h1("3. Data")
h2("3.1 HWAI corpus and cleaning")
para(f"The released files contain {D['rows_raw']:,} articles, {D['raw_class_counts']['0']:,} per class. This is slightly fewer than the 44,162 stated in our proposal. We removed {D['removed_too_short']} texts with fewer than five words and {D['removed_duplicates']} duplicates, all from the human class, leaving {D['rows_clean']:,} articles.")
para("Three further steps protect the validity of the results:")
bullets(["**Common text format.** HWAI lost its line breaks and contains no parentheses, while HC3 and RAID have both. One normalisation function is applied to every corpus (quotes, dashes, spacing, parentheses, Markdown marks), so models cannot rely on formatting.",
         f"**Topic-aware split.** Each AI article has a human counterpart on the same topic, but the files do not say which. We recovered {D['topic_pairs_found']:,} pairs as mutual nearest neighbours in TF-IDF space and kept each pair within one split.",
         "**Test data kept separate.** Tuning used only training and validation data. The test set and both external corpora were used only for evaluation."])
table(["Split", "Human", "AI", "Total"], [[n.capitalize(), f"{s[n]['0']:,}", f"{s[n]['1']:,}", f"{s[n]['0'] + s[n]['1']:,}"] for n in ("train", "val", "test")],
      [4, 3, 3, 3], "HWAI split after cleaning (80/10/10 by topic group)")
h2("3.2 Exploration")
figure(FIGURES / "fig1_length.png", "Distribution of article length in the cleaned corpus", 13)
para(f"AI articles are somewhat longer. To check that length does not explain the results, we trained a classifier on word count alone. It reaches only {pc(E['length_only']['accuracy'],1)} accuracy, so the main models must be using other information.")
h2("3.3 External test corpora")
para(f"From HC3 we sampled 400 human and 400 AI texts in each of 5 domains. From the non-adversarial part of RAID we sampled 440 human and 440 AI texts in each of 8 domains, with 40 texts from each of 11 generators. Texts under 20 words were excluded. HC3's human answers are stored with spaces between tokens (\u201cdo n't\u201d), so we rejoined them to remove an obvious giveaway.")

h1("4. Methodology")
h2("4.1 TF-IDF with Logistic Regression and SVM")
para(f"Texts are represented by sublinear TF-IDF weights over at most 200,000 word features that occur in at least three documents. We tuned the n-gram range and the regularisation strength C with 3-fold cross-validation on the training set, grouped by topic, refitting the vectoriser inside every fold. The best settings were unigrams plus bigrams with C = {K['logreg']['C']:g} for Logistic Regression (CV F1 {K['logreg']['cv_f1']:.4f}) and C = {K['svm']['C']:g} for the SVM (CV F1 {K['svm']['cv_f1']:.4f}). Both are the largest values tried, but the curves in Figure 2 are flat there.")
figure(FIGURES / "fig2_cv.png", "Cross-validation F1 by regularisation strength and n-gram range", 14)
h2("4.2 DistilBERT")
c = T["config"]
para(f"We fine-tuned distilbert-base-uncased ({T['parameters']/1e6:.0f} million parameters) with AdamW, learning rate {c['lr']:g}, batch size {c['batch']}, 10% warm-up and mixed precision, for {c['epochs']} epochs. A limit of 256 tokens would have cut 47% of the training articles, so we used 512, which cuts {pc(T['truncated_share'],0)}. The checkpoint with the best validation F1 was kept.")
table(["Epoch", "Training loss", "Validation loss", "Validation accuracy", "Validation F1"],
      [[h["epoch"], f"{h['train_loss']:.4f}", f"{h['val_loss']:.4f}", pc(h["val_acc"]), f"{h['val_f1']:.4f}"] for h in T["history"]],
      [2, 3.2, 3.2, 3.8, 3.2], "DistilBERT training history")
figure(FIGURES / "fig3_training.png", "DistilBERT training and validation loss", 13.5)
para(f"Epoch {T['best_epoch']} was best. After that, training loss kept falling while validation loss rose, which is overfitting. One epoch of about five minutes is enough for this corpus.")
h2("4.3 Evaluation")
para("AI-generated is the positive class, so precision falls when human writers are wrongly accused and recall falls when AI text is missed. We also report the false positive rate (FPR), the share of human texts flagged as AI. ROC-AUC measures ranking quality independently of the decision threshold. Confidence intervals use 1,000 bootstrap samples, and pairs of models are compared with an exact McNemar test.")

h1("5. Results on HWAI")
h2("5.1 Overall performance")
table(["Model", "Accuracy (95% CI)", "Precision", "Recall", "F1", "FPR", "ROC-AUC"],
      [[N[m], f"{pc(R[m]['accuracy'])} ({R[m]['acc_ci95'][0]*100:.1f}\u2013{R[m]['acc_ci95'][1]*100:.1f})", f"{R[m]['precision']:.4f}", f"{R[m]['recall']:.4f}", f"{R[m]['f1']:.4f}", pc(R[m]['fpr']), f"{R[m]['roc_auc']:.4f}"] for m in N],
      [3.6, 4, 1.9, 1.7, 1.7, 1.6, 1.9], f"Test results on HWAI (n = {R['svm']['n']:,})")
figure(FIGURES / "fig4_confusion.png", "Confusion matrices on the HWAI test set", 15)
a, b = mc["logreg", "distilbert"], mc["svm", "distilbert"]
para(f"DistilBERT makes {err['distilbert']} errors, against {err['logreg']} for Logistic Regression and {err['svm']} for the SVM. The gap is statistically significant (McNemar p = {a['p']:.3f} and p = {b['p']:.3f}) but amounts to less than half a percentage point. It comes almost entirely from recall: DistilBERT misses {R['distilbert']['fn']} AI articles, the others {R['logreg']['fn']} and {R['svm']['fn']}. All three wrongly flag about 0.8\u20130.9% of human articles. The two TF-IDF models are statistically indistinguishable (p = {mc['logreg','svm']['p']:.2f}).")
h2("5.2 Effect of text length")
figure(FIGURES / "fig7_length_robustness.png", "Accuracy when only the first words of each test article are shown", 13)
para(f"Short texts are much harder. With the first 100 words DistilBERT keeps {pc(tr.accuracy['distilbert',100],1)} accuracy and the SVM {pc(tr.accuracy['svm',100],1)}. With 25 words all models drop to about 71\u201372%, mostly because they label AI text as human.")
h2("5.3 Computational cost")
table(["Model", "Final training time", "Hardware", "Prediction per text", "Size on disk"],
      [[N[m], f"{K[m]['fit_seconds']:.0f} s", "CPU", f"{R[m]['ms_per_text_incl_load']:.1f} ms", f"{K[m]['size_mb']:.0f} MB"] for m in ("logreg", "svm")] +
      [[N["distilbert"], f"{T['train_seconds']/60:.1f} min (3 epochs)", "GPU (RTX 2060)", f"{R['distilbert']['ms_per_text_incl_load']:.1f} ms", f"{T['size_mb']:.0f} MB"]],
      [3.6, 4, 3.2, 3.2, 2.4], "Training and prediction cost (prediction time includes loading the model)")
para(f"The full cross-validation search for both TF-IDF models took {K['cv_seconds']:.0f} seconds. DistilBERT used {T['peak_gpu_gb']:.1f} GB of GPU memory. For Wikipedia-style text, the TF-IDF models offer nearly the same accuracy at a small fraction of the cost.")
h2("5.4 What the TF-IDF model learns")
figure(FIGURES / "fig8_features.png", "Strongest Logistic Regression features for each class", 14)
para("Words such as \u201coverall\u201d, \u201csignificant\u201d, \u201cunique\u201d, \u201clegacy\u201d and \u201ccrucial\u201d point to ChatGPT, reflecting its habit of summarising and praising a subject. Human articles are marked by plain function words and specific connections (\u201cat\u201d, \u201cby\u201d, \u201cafter\u201d, \u201calthough\u201d). Others, such as \u201cborn on\u201d, reflect how this corpus phrases biographies. Such cues are specific to the corpus, which helps explain the next result.")

h1("6. Cross-Domain Generalisation")
para("This is the main contribution of the project. The models trained on HWAI are applied unchanged to HC3 and RAID.")
table(["Model", "Test corpus", "Accuracy", "Precision", "Recall", "F1", "FPR", "ROC-AUC"],
      [[N[m], d, pc(v["accuracy"], 1), f"{v['precision']:.3f}", f"{v['recall']:.3f}", f"{v['f1']:.3f}", pc(v["fpr"], 1), f"{v['roc_auc']:.3f}"]
       for m in N for d, v in (("HWAI", R[m]), ("HC3", O[m, "HC3"]), ("RAID", O[m, "RAID"]))],
      [3.6, 2.3, 1.9, 1.8, 1.6, 1.5, 1.6, 1.9], "In-domain and cross-domain performance", left=2)
figure(FIGURES / "fig5_cross_domain.png", "Accuracy by domain; every set is balanced, so 50% equals guessing", 12.5)
bullets([f"**All models degrade sharply.** The SVM loses {100*(R['svm']['accuracy']-O['svm','HC3']['accuracy']):.0f} points on HC3 and {100*(R['svm']['accuracy']-O['svm','RAID']['accuracy']):.0f} on RAID; DistilBERT loses {100*(R['distilbert']['accuracy']-O['distilbert','HC3']['accuracy']):.0f} and {100*(R['distilbert']['accuracy']-O['distilbert','RAID']['accuracy']):.0f}.",
         f"**DistilBERT transfers better, but not everywhere.** It has the highest accuracy in {wins} of 13 domains. In poetry ({pc(dom.distilbert['RAID','poetry'],1)}) it is worse than both TF-IDF models, and for recipes every model is close to guessing.",
         f"**Human writers can be wrongly accused.** The FPR rises from under 1% on HWAI to {pc(O['logreg','RAID']['fpr'],1)} (Logistic Regression) and {pc(O['distilbert','RAID']['fpr'],1)} (DistilBERT) on RAID. For book summaries it reaches {pc(book_fpr,0)} even with DistilBERT.",
         "**Part of the failure is the threshold.** For recipes DistilBERT has 50.6% accuracy but a ROC-AUC of 0.776. It still ranks AI texts higher, but almost all scores fall below the 0.5 cut-off. Recalibrating with a few labelled examples from the new domain could recover some accuracy; we did not test this."])
h2("6.1 Which language models are detected?")
figure(FIGURES / "fig6_generators.png", "Share of AI texts detected for each RAID generator (320 texts each)", 13)
para(f"Chat-tuned models are caught far more often than the non-chat models (GPT-2, GPT-3, Mistral, MPT and Cohere): on average {pc(gen.distilbert[chat].mean(),0)} against {pc(gen.distilbert[base].mean(),0)} for DistilBERT, and {pc(gen.svm[chat].mean(),0)} against {pc(gen.svm[base].mean(),0)} for the SVM. The detectors appear to have learned the style of ChatGPT-like assistants rather than a general signature of machine text. The TF-IDF models detect more texts from most chat models than DistilBERT does, but they also flag about twice as many human texts.")

h1("7. Error Analysis")
e = E["errors"]
para(f"Of {R['svm']['n']:,} test articles, {e['any_wrong']} were misclassified by at least one model and {e['all_models_wrong']} by all three. Misclassified articles are shorter, with a median of {e['median_words_any_wrong']:.0f} words against {e['median_words_correct']:.0f} for the rest. Reading the errors suggests two patterns:")
bullets(["**Human text flagged as AI:** short, polished introductions with general statements. One example is a biography of an activist who is \u201cbest known for his work opposing the development of the Alberta oil sands\u201d.",
         "**AI text passed as human:** dense, factual articles with dates, names and figures and no concluding summary. Examples are ChatGPT's articles on Rugby union at the Summer Olympics, the Taylor\u2013Burton Diamond and Croatia."])
para("The full list is in results/misclassified_test.csv.")

h1("8. Discussion")
para("The proposal expected contextual models to be more effective than TF-IDF. The results support this, with qualifications. In-domain the advantage is real but tiny, because the task is nearly solved by word statistics alone. Out of domain the advantage is larger on HC3 (about 9 points), small on RAID (about 3 points), and reversed for poetry.")
para("The wider lesson concerns evaluation. A detector reported as \u201c99% accurate\u201d may be close to guessing on a different genre and may flag many human authors. These models should not be used as the sole evidence of misconduct.")

h1("9. Limitations")
bullets(["DistilBERT was trained with one random seed, so run-to-run variation is not measured.",
         f"Topic pairs were inferred, not given. {D['topic_pairs_found']:,} pairs were found for about 22,000 AI articles, so some related articles may still fall in different splits.",
         "HC3 and RAID differ from HWAI in domain, generator, prompts and formatting at the same time. The drop cannot be attributed to a single cause, and some formatting differences may survive normalisation.",
         "All generators tested date from 2023 or earlier. Performance on newer models is unknown.",
         "Only English was tested, and paraphrased or deliberately disguised AI text was not."])
h1("10. Conclusion and Future Work")
para(f"All three detectors perform very well on HWAI, with DistilBERT best at {pc(R['distilbert']['accuracy'])}. TF-IDF with a linear classifier comes within half a point and trains in seconds. None of them generalises reliably: average accuracy on RAID is {pc(O['logreg','RAID']['accuracy'],0)}\u2013{pc(O['distilbert','RAID']['accuracy'],0)}. Useful next steps are training on several domains and generators, calibrating the threshold for each domain, repeating DistilBERT with several seeds, and testing newer language models and paraphrased text.")

h1("References")
for t in ("Dugan, L., et al. (2024). RAID: A Shared Benchmark for Robust Evaluation of Machine-Generated Text Detectors. Proceedings of ACL 2024.",
          "Guo, B., et al. (2023). How Close is ChatGPT to Human Experts? Comparison Corpus, Evaluation, and Detection. arXiv:2301.07597.",
          "Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. Journal of Machine Learning Research, 12, 2825\u20132830.",
          "Sanh, V., Debut, L., Chaumond, J., & Wolf, T. (2019). DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter. arXiv:1910.01108.",
          "Singh, A., Sharma, D., Nandy, A., & Singh, V. K. (2024). Towards a large sized curated and annotated corpus for discriminating between human written and AI generated texts: A case study of text sourced from Wikipedia and ChatGPT. Natural Language Processing Journal, 6, 100050. https://doi.org/10.1016/j.nlp.2023.100050"):
    p = para(t, AL.LEFT); p.paragraph_format.left_indent = Cm(1); p.paragraph_format.first_line_indent = Cm(-1)

h1("Appendix: Reproducing the Results")
para("Install the packages in requirements.txt, place the three datasets as described in README.md, and run python run_all.py. Random seeds are fixed at 42; small GPU differences are still possible.")
table(["File", "Purpose"], [["src/01_prepare_hwai.py", "Cleaning, topic pairing and splitting"], ["src/02_prepare_external.py", "HC3 and RAID test samples"],
      ["src/03_train_classical.py", "Cross-validation and training of the TF-IDF models"], ["src/04_train_distilbert.py", "DistilBERT fine-tuning"],
      ["src/05_evaluate.py", "All tests, significance and error analysis"], ["src/06_figures.py", "Figures"], ["src/predict.py", "Demo: classify any text"],
      ["NLP_Project.ipynb", "Executed walkthrough of all phases"]], [6, 9.5], "Project files", left=2)
doc.save(ROOT / "report/NLP_Project_Report.docx"); print("saved")
