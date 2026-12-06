"""
Emoji-aware sentiment analysis on the Twitter US Airline dataset (Tweets.csv).

Overfitting / leakage safeguards built in:
  1. Duplicates (retweets) are dropped BEFORE splitting.
  2. Stratified split FIRST (80/10/10) -> every later step uses train only.
  3. Class imbalance is handled inside training (class weights, or oversampling of the
     TRAIN split only), never on the full dataset, so no synthetic sample can leak into test.
  4. ML: hyperparameters tuned with 5-fold CV on the dev set; test set touched once.
  5. BERT: early stopping + best-checkpoint chosen on the validation set,
     weight decay, warmup, gradient clipping; test set touched once.
  6. Negations ("not", "no", "never") are kept (stop-word removal would hurt).

Paper variants (Khan et al., 2025) map to flags as:
  Variant I   : --emoji remove  --balance none
  Variant II  : --emoji builtin --balance oversample
  Variant III : --emoji custom  --emoji-dict emojixt_starter.json --balance oversample
"oversample" = SMOTE for TF-IDF models, random oversampling for BERT, applied to the
TRAIN split only (the paper does not say the split came first; doing it after is leak-free).

All runs are logged to MLflow (params, metrics, model). Registry: see notebook.

Install:  pip install pandas scikit-learn imbalanced-learn emoji torch transformers mlflow
"""
import argparse
import contextlib
import copy
import json
import os
import random
import re

import emoji
import numpy as np
import mlflow
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

LABELS = ["negative", "neutral", "positive"]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}

# ----------------------------------------------------------------------------
# Text handling
# ----------------------------------------------------------------------------
EMOTICONS = {
    ":)": "happy", ":-)": "happy", "(:": "happy", ":d": "laugh", ":-d": "laugh",
    ":(": "sad", ":-(": "sad", "):": "sad", ":'(": "crying", ";)": "wink",
    ";-)": "wink", ":/": "unsure", ":-/": "unsure", ":p": "playful",
    ":-p": "playful", ":o": "surprised", "<3": "love", "</3": "heartbroken",
}
_EMOTICON_RE = re.compile(
    "(" + "|".join(re.escape(k) for k in sorted(EMOTICONS, key=len, reverse=True)) + ")(?![A-Za-z])",
    flags=re.IGNORECASE,
)
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_MENTION_RE = re.compile(r"@\w+")


def load_custom_dict(path):
    """JSON file: {"😍": "love", "😡": "angry", ...} (your EMOJIXT-style dictionary)."""
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    return {k.replace("\ufe0f", ""): v for k, v in d.items()}


def handle_emoji(text, mode, custom=None):
    """mode: remove | builtin | custom. Runs on RAW text (before lowercasing/cleaning)."""
    if mode == "remove":
        text = emoji.replace_emoji(text, " ")
        return _EMOTICON_RE.sub(" ", text)

    def builtin_name(data):
        return data["en"].strip(":").replace("_", " ")

    if mode == "builtin":
        text = emoji.replace_emoji(text, lambda ch, data: " " + builtin_name(data) + " ")
    elif mode == "custom":
        def repl(ch, data):
            word = custom.get(ch.replace("\ufe0f", ""))
            return " " + (word if word else builtin_name(data)) + " "  # fallback to built-in name
        text = emoji.replace_emoji(text, repl)
    else:
        raise ValueError(mode)
    return _EMOTICON_RE.sub(lambda m: " " + EMOTICONS[m.group(1).lower()] + " ", text)


def clean_text(text, emoji_mode, custom=None, light=False):
    """light=True keeps casing/punctuation (for BERT); light=False is for TF-IDF models."""
    text = _URL_RE.sub(" ", text)  # URLs first, or "http://" gets read as the ":/" emoticon
    text = _MENTION_RE.sub(" ", text)
    text = handle_emoji(text, emoji_mode, custom)
    text = text.replace("#", " ")
    if not light:
        text = re.sub(r"[^a-zA-Z' ]+", " ", text.lower())  # keep apostrophes (don't, can't)
    return re.sub(r"\s+", " ", text).strip()


# ----------------------------------------------------------------------------
# Data + split (done ONCE, before any model sees anything)
# ----------------------------------------------------------------------------
def load_and_split(path, seed):
    df = pd.read_csv(path)[["text", "airline_sentiment"]].dropna()
    df = df.drop_duplicates(subset="text").reset_index(drop=True)
    df["y"] = df["airline_sentiment"].map(LABEL2ID)
    train, tmp = train_test_split(df, test_size=0.2, stratify=df["y"], random_state=seed)
    val, test = train_test_split(tmp, test_size=0.5, stratify=tmp["y"], random_state=seed)
    print(f"train={len(train)} val={len(val)} test={len(test)} | "
          f"emoji share in raw text: {df['text'].map(emoji.emoji_count).gt(0).mean():.1%}")
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def report(name, y_true, y_pred):
    print(f"\n===== {name} (TEST) =====")
    acc = accuracy_score(y_true, y_pred)
    mf1 = f1_score(y_true, y_pred, average="macro")
    print(f"accuracy={acc:.4f}  macro-F1={mf1:.4f}")
    print(classification_report(y_true, y_pred, target_names=LABELS, digits=3))
    cm = confusion_matrix(y_true, y_pred)
    print("confusion matrix (rows=true, cols=pred):\n", cm)
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1, 2], zero_division=0)
    m = {"test_accuracy": acc, "test_macro_f1": mf1,
         "test_macro_precision": float(np.mean(p)), "test_macro_recall": float(np.mean(r))}
    for i, l in enumerate(LABELS):
        m[f"test_{l}_precision"], m[f"test_{l}_recall"], m[f"test_{l}_f1"] = float(p[i]), float(r[i]), float(f[i])
    return m, cm


# ----------------------------------------------------------------------------
# MLflow helpers (no-ops when --no-mlflow)
# ----------------------------------------------------------------------------
def mlflow_setup(args):
    if not args.mlflow:
        return
    if args.tracking_uri:
        mlflow.set_tracking_uri(args.tracking_uri)
    elif not os.environ.get("MLFLOW_TRACKING_URI"):
        mlflow.set_tracking_uri("sqlite:///mlflow.db")  # supports the Model Registry
    mlflow.set_experiment(args.experiment)


def run_ctx(args, run_name):
    return mlflow.start_run(run_name=run_name) if args.mlflow else contextlib.nullcontext()


def variant_tag(args):
    if args.emoji == "remove" and args.balance == "none":
        return "I"
    if args.emoji == "builtin" and args.balance == "oversample":
        return "II"
    if args.emoji == "custom" and args.balance == "oversample":
        return "III"
    return "ablation"


def log_common(args, params, metrics, cm):
    if not args.mlflow:
        return
    mlflow.set_tag("paper_variant", variant_tag(args))
    mlflow.log_params({k: str(v)[:250] for k, v in params.items()})
    mlflow.log_metrics({k: float(v) for k, v in metrics.items()})
    mlflow.log_dict(cm.tolist(), "confusion_matrix.json")


def log_model_safe(logger, model, name="model", **kw):
    """mlflow 3 uses name=, mlflow 2 uses artifact_path=. Never crash the run over logging."""
    try:
        try:
            logger(model, name=name, **kw)
        except TypeError:
            logger(model, artifact_path=name, **kw)
    except Exception as e:  # noqa
        print("WARNING: model logging failed:", repr(e)[:200])


# ----------------------------------------------------------------------------
# Classical ML: TF-IDF + CV-tuned classifiers
# ----------------------------------------------------------------------------
def run_ml(train, val, test, emoji_mode, custom, seed, args):
    dev = pd.concat([train, val], ignore_index=True)  # CV replaces the val split here
    X_dev = dev["text"].map(lambda t: clean_text(t, emoji_mode, custom)).tolist()
    X_te = test["text"].map(lambda t: clean_text(t, emoji_mode, custom)).tolist()
    y_dev, y_te = dev["y"].values, test["y"].values

    cw = "balanced" if args.balance == "weights" else None
    cw_rf = "balanced_subsample" if args.balance == "weights" else None
    candidates = {
        "LR": (LogisticRegression(max_iter=3000, class_weight=cw), {"clf__C": [0.3, 1, 3]}),
        "SVM": (LinearSVC(class_weight=cw), {"clf__C": [0.05, 0.1, 0.3, 1]}),
        "MNB": (MultinomialNB(), {"clf__alpha": [0.1, 0.3, 1.0]}),
        "RF": (RandomForestClassifier(n_estimators=300, class_weight=cw_rf, n_jobs=-1, random_state=seed),
               {"clf__min_samples_leaf": [2, 5], "clf__max_features": ["sqrt"]}),
    }
    if args.balance == "oversample":
        from imblearn.over_sampling import SMOTE
        from imblearn.pipeline import Pipeline as PipeCls   # SMOTE runs ONLY on training folds
    else:
        PipeCls = Pipeline
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    results = {}
    for name, (clf, grid) in candidates.items():
        steps = [("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=20000))]
        if args.balance == "oversample":
            steps.append(("smote", SMOTE(random_state=seed, k_neighbors=5)))
        steps.append(("clf", clf))
        pipe = PipeCls(steps)  # vectorizer + SMOTE are re-fit inside each CV fold -> no leakage
        gs = GridSearchCV(pipe, grid, cv=cv, scoring="f1_macro", n_jobs=-1, refit=True)
        gs.fit(X_dev, y_dev)
        train_f1 = f1_score(y_dev, gs.predict(X_dev), average="macro")
        print(f"\n[{name}] best={gs.best_params_}  CV macro-F1={gs.best_score_:.4f}  "
              f"train macro-F1={train_f1:.4f}  (big train-CV gap = overfitting)")
        metrics, cm = report(f"{name} / emoji={emoji_mode} / balance={args.balance}", y_te, gs.predict(X_te))
        results[name] = metrics
        run_name = f"{name}-{emoji_mode}-{args.balance}-s{seed}"
        with run_ctx(args, run_name):
            params = {"model": name, "family": "ml", "emoji": emoji_mode, "balance": args.balance, "seed": seed,
                      "features": "tfidf(1-2gram,min_df=2,max_features=20000)", "cv_folds": 5, **gs.best_params_}
            log_common(args, params, {**metrics, "cv_macro_f1": gs.best_score_, "train_macro_f1": train_f1,
                                      "selection_macro_f1": gs.best_score_}, cm)
            if args.mlflow:
                import mlflow.sklearn
                log_model_safe(mlflow.sklearn.log_model, gs.best_estimator_, serialization_format="cloudpickle")
    return results


# ----------------------------------------------------------------------------
# BERT fine-tuning with early stopping on validation macro-F1
# ----------------------------------------------------------------------------
def run_bert(train, val, test, emoji_mode, custom, seed, args):
    run_name = f"BERT-{emoji_mode}-{args.balance}-s{seed}"
    with run_ctx(args, run_name):
        return _run_bert(train, val, test, emoji_mode, custom, seed, args)


def _run_bert(train, val, test, emoji_mode, custom, seed, args):
    import torch
    from torch.utils.data import DataLoader, TensorDataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.bert_name)

    def encode(df, shuffle):
        texts = df["text"].map(lambda t: clean_text(t, emoji_mode, custom, light=True)).tolist()
        enc = tok(texts, truncation=True, max_length=args.max_len, padding="max_length", return_tensors="pt")
        ds = TensorDataset(enc["input_ids"], enc["attention_mask"], torch.tensor(df["y"].values))
        g = torch.Generator().manual_seed(seed)
        return DataLoader(ds, batch_size=args.batch_size, shuffle=shuffle, generator=g if shuffle else None)

    if args.balance == "oversample":  # random oversampling of minority classes, TRAIN split only
        mx = train["y"].value_counts().max()
        parts = [g.sample(mx, replace=True, random_state=seed) if len(g) < mx else g for _, g in train.groupby("y")]
        train = pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)
    dl_tr, dl_va, dl_te = encode(train, True), encode(val, False), encode(test, False)

    model = AutoModelForSequenceClassification.from_pretrained(args.bert_name, num_labels=3).to(device)
    weights = None
    if args.balance == "weights":  # imbalance handled by the loss
        counts = np.bincount(train["y"].values, minlength=3)
        weights = torch.tensor(len(train) / (3 * counts), dtype=torch.float, device=device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)
    if args.mlflow:
        mlflow.log_params({"model": "BERT", "family": "bert", "emoji": emoji_mode, "balance": args.balance,
                           "seed": seed, "bert_name": os.path.basename(str(args.bert_name)), "max_len": args.max_len,
                           "batch_size": args.batch_size, "lr": args.lr, "max_epochs": args.epochs,
                           "patience": args.patience, "weight_decay": 0.01, "warmup": 0.1, "train_size": len(train)})
        mlflow.set_tag("paper_variant", variant_tag(args))

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total = len(dl_tr) * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * total), total)

    @torch.no_grad()
    def predict(dl):
        model.eval()
        preds = []
        for ids, mask, _ in dl:
            logits = model(input_ids=ids.to(device), attention_mask=mask.to(device)).logits
            preds.append(logits.argmax(-1).cpu())
        return torch.cat(preds).numpy()

    best_f1, best_state, bad = -1.0, None, 0
    for ep in range(1, args.epochs + 1):
        model.train()
        run_loss = 0.0
        for ids, mask, y in dl_tr:
            ids, mask, y = ids.to(device), mask.to(device), y.to(device)
            loss = loss_fn(model(input_ids=ids, attention_mask=mask).logits, y)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            run_loss += loss.item()
        va_f1 = f1_score(val["y"].values, predict(dl_va), average="macro")
        print(f"epoch {ep}: train loss={run_loss / len(dl_tr):.4f}  val macro-F1={va_f1:.4f}")
        if args.mlflow:
            mlflow.log_metrics({"train_loss": run_loss / len(dl_tr), "val_macro_f1": va_f1}, step=ep)
        if va_f1 > best_f1:
            best_f1, bad = va_f1, 0
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
        else:
            bad += 1
            if bad >= args.patience:
                print("early stopping")
                break

    model.load_state_dict(best_state)  # restore best-on-validation weights
    metrics, cm = report(f"BERT / emoji={emoji_mode} / balance={args.balance}", test["y"].values, predict(dl_te))
    if args.mlflow:
        mlflow.set_tag("paper_variant", variant_tag(args))
        mlflow.log_metrics({**metrics, "best_val_macro_f1": best_f1, "selection_macro_f1": best_f1})
        mlflow.log_dict(cm.tolist(), "confusion_matrix.json")
        import tempfile, mlflow.pytorch
        with tempfile.TemporaryDirectory() as d:
            tok.save_pretrained(d)
            mlflow.log_artifacts(d, "tokenizer")
        log_model_safe(mlflow.pytorch.log_model, model.cpu())
    return metrics


# ----------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="Tweets.csv")
    p.add_argument("--model", choices=["ml", "bert"], default="ml")
    p.add_argument("--emoji", choices=["remove", "builtin", "custom"], default="builtin")
    p.add_argument("--emoji-dict", default=None, help="JSON {emoji: word} for --emoji custom")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--bert-name", default="bert-base-uncased")
    p.add_argument("--max-len", type=int, default=80)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--patience", type=int, default=2)
    p.add_argument("--balance", choices=["none", "weights", "oversample"], default="weights",
                   help="none | class weights | oversample (SMOTE for ML, random oversampling for BERT; train split only)")
    p.add_argument("--experiment", default="emoji-sentiment-airline")
    p.add_argument("--tracking-uri", default=None, help="e.g. http://<your-mlflow-server>:5000 ; default sqlite:///mlflow.db")
    p.add_argument("--no-mlflow", dest="mlflow", action="store_false")
    args = p.parse_args()
    mlflow_setup(args)

    random.seed(args.seed)
    np.random.seed(args.seed)
    custom = None
    if args.emoji == "custom":
        if not args.emoji_dict:
            raise SystemExit("--emoji custom needs --emoji-dict path/to/dict.json")
        custom = load_custom_dict(args.emoji_dict)

    train, val, test = load_and_split(args.data, args.seed)
    if args.model == "ml":
        res = run_ml(train, val, test, args.emoji, custom, args.seed, args)
    else:
        res = run_bert(train, val, test, args.emoji, custom, args.seed, args)
    with open(f"results_{args.model}_{args.emoji}_{args.balance}_seed{args.seed}.json", "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
