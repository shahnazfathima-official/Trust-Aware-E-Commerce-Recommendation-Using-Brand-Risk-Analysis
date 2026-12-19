# Stage 4 - Experiment 1 BERT-only Baseline

- Model: `sentence-transformers/all-MiniLM-L6-v2` frozen mean-pooled embeddings (384d, max_length=128) + balanced LogisticRegression
- Selected candidate: logreg_C1; threshold tuned on validation = 0.52 (val F1 = 0.3281)
- Test metrics: Accuracy=0.6832, Precision=0.2285, Recall=0.5859, F1=0.3287, PR-AUC=0.245, ROC-AUC=0.6875, ECE=0.315, Brier=0.2197

Note: this is a frozen BERT-family transformer encoder baseline (no fine-tuning) to fit CPU-only compute. The same 70/15/15 stratified split as Stage 2 is used; test split is untouched during threshold tuning.