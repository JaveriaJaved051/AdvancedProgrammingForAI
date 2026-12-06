# Emoji-Aware Sentiment Analysis on US Airline Tweets (ML + BERT, tracked with MLflow)
 
Assignment 2 (MAI608/AIC530, COMSATS University Islamabad): implementation of
*"Sentiment analysis of emoji fused reviews using machine learning and BERT"* (Khan, Majumdar & Mondal, Scientific Reports 15:7538, 2025; PDF included in this repo), with experiment tracking in MLflow and a comparison against the paper's reported results.
 
## What was implemented
- **Dataset:** Twitter US Airline Sentiment (Kaggle), 3 classes (negative / neutral / positive). Duplicate tweets removed, leaving 14,427 tweets; stratified 80/10/10 split (train 11,541 / val 1,443 / test 1,443).
- **The paper's three variants**
  - **Variant I:** emojis/emoticons removed, no augmentation.
  - **Variant II:** emojis replaced by words from a built-in emoji dictionary (`emoji` library) + augmentation.
  - **Variant III:** emojis replaced by sentiment words from a custom dictionary + augmentation. The authors' EMOJIXT dictionary is not public, so `emojixt_starter.json` (127 emojis, written by me) is used instead.
- **Models:** Logistic Regression, Linear SVM, Multinomial Naive Bayes, Random Forest on TF-IDF (1-2 grams), and fine-tuned `bert-base-uncased` (max length 80, batch 16, lr 2e-5, AdamW, early stopping on validation macro-F1, at most 5 epochs).
- **Metrics:** accuracy, per-class and macro precision / recall / F1, confusion matrix (as in the paper).
- **MLflow:** every model x variant is a run (parameters, metrics, per-epoch BERT loss/validation F1, confusion matrix, model). Best model chosen on CV/validation macro-F1 (never on the test set) and registered in the Model Registry as `emoji-sentiment-best` (alias `champion`). Screenshots are in `screenshots/`.
 
## Deliberate differences from the paper
| Paper | This project | Why |
|---|---|---|
| Whole dataset balanced (SMOTE) before training; the order of split and augmentation is not stated | Oversampling (SMOTE for TF-IDF models, random oversampling for BERT) on the **training split only**; SMOTE re-fit inside each CV fold | Oversampling before the split can leak synthetic neighbours of test tweets into training |
| Duplicates not mentioned | Duplicate tweets removed before the split | Retweets can appear in both train and test |
| Stemming, stop-word removal | Neither | Stop-word removal deletes negations ("not", "never") |
| TF-IDF and Word2Vec features | TF-IDF only | Time |
| 10 epochs, lr 3e-5 | Early stopping (max 5 epochs), lr 2e-5 | Avoid overfitting |
| EMOJIXT dictionary | Own 127-emoji dictionary | EMOJIXT not public |
 
## Results (held-out test set, seed 1)
Accuracy: this project vs the paper's Table 2.
 
| Model | Variant | Paper acc. | My acc. | Diff. | My macro-F1 |
|---|---|---|---|---|---|
| SVM | I | 0.72 | 0.789 | +0.069 | 0.720 |
| SVM | II | 0.74 | 0.786 | +0.046 | 0.729 |
| SVM | III | 0.74 | 0.789 | +0.049 | 0.732 |
| LR | I | 0.73 | 0.796 | +0.066 | 0.728 |
| LR | II | 0.75 | 0.782 | +0.032 | 0.719 |
| LR | III | 0.75 | 0.791 | +0.041 | 0.737 |
| RF | I | 0.73 | 0.745 | +0.015 | 0.619 |
| RF | II | 0.85 | 0.770 | -0.080 | 0.683 |
| RF | III | 0.85 | 0.776 | -0.074 | 0.694 |
| MNB | I | 0.67 | 0.773 | +0.103 | 0.679 |
| MNB | II | 0.81 | 0.784 | -0.026 | 0.725 |
| MNB | III | 0.80 | 0.783 | -0.017 | 0.723 |
| **BERT** | I | 0.85 | 0.827 | -0.023 | 0.780 |
| **BERT** | II | 0.91 | 0.829 | -0.081 | 0.784 |
| **BERT** | III | 0.92 | 0.818 | -0.102 | 0.767 |
 
Ablation (class weights instead of oversampling; remove vs built-in emoji words), test macro-F1:
 
| Model | remove | built-in |
|---|---|---|
| SVM | 0.728 | 0.731 |
| LR | 0.728 | 0.744 |
| RF | 0.722 | 0.725 |
| MNB | 0.680 | 0.688 |
 
## Discussion
- **The paper's headline gains are not reproduced.** The paper reports BERT improving from 85% (Variant I) to 91-92% (Variants II/III). Here BERT scores 82.7% / 82.9% / 81.8%, i.e. no improvement from emoji handling plus augmentation, and Variant III (my own dictionary) is the lowest. For the classical models, Variant I baselines are already stronger than the paper's (e.g. LR 0.796 vs 0.73).
- **Possible explanation (not proven):** in the paper, Random Forest jumps from 73% to 85% exactly when augmentation is introduced. This is what one would expect if augmented samples leak across the train/test split. The paper does not say whether the split came first and its code is not available, so this remains a hypothesis.
- **Emoji effect is small and unconfirmed.** Only about 3.4% of tweets contain emojis (about 50 test tweets). Under identical imbalance handling (ablation), converting emojis to words scored slightly higher than removing them for all four classical models, but by only 0.003-0.016 macro-F1, with a single seed. For BERT, the three variants differ by up to 0.017 macro-F1, within what a single seed can produce.
- **Model selection noise:** the validation set picked BERT-custom (validation macro-F1 0.798), which had the lowest test macro-F1 (0.767) among the BERT runs. Differences of this size are within noise.
- **Hardest class:** neutral (F1 about 0.64-0.67 for BERT).
 
## Limitations
- One dataset, one seed (seed 1); no significance testing. Repeating with several seeds would be the next step.
- Own emoji dictionary instead of EMOJIXT; Word2Vec features not used.
- The registered champion (`emoji-sentiment-best`, version 2, alias `champion`) is the run `BERT-custom-oversample-s1`, chosen by the highest validation macro-F1 (0.798), not by test score. It had the lowest test macro-F1 (0.767) of the three BERT runs, so the selection is within noise. Version 1 is an earlier registration from the classical-ML runs.
 
## Repository contents
- `Sentiment_analysis_of_emoji_fused.pdf` - the paper
- `Assignment2_Emoji_Sentiment_MLflow.ipynb` - ML runs for all three variants (+ ablations) logged to MLflow
- `Notebook_BERT_only_continue.ipynb` - BERT runs for the three variants, registry, paper comparison and analysis
- `emoji_sentiment.py` - the complete pipeline (cleaning, split, ML, BERT, MLflow logging)
- `emojixt_starter.json` - custom emoji dictionary (Variant III)
- `relocate_mlflow.py` - fixes stored artifact paths so the Kaggle MLflow store opens on another machine
- `paper_vs_mine.csv` - comparison table
- `screenshots/` - MLflow UI screenshots
 
## Run it
```bash
pip install pandas scikit-learn imbalanced-learn emoji torch transformers mlflow
python emoji_sentiment.py --data Tweets.csv --model ml   --emoji remove  --balance none       # Variant I
python emoji_sentiment.py --data Tweets.csv --model bert --emoji builtin --balance oversample  # Variant II
python emoji_sentiment.py --data Tweets.csv --model bert --emoji custom  --balance oversample --emoji-dict emojixt_starter.json  # Variant III
mlflow ui --backend-store-uri sqlite:///mlflow.db
```
 
