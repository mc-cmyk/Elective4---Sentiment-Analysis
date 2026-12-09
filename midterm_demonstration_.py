"""""
Scope: English and Tagalog/Taglish; Bisaya reviews are dropped. It only
writes the experiment cache to output/midterm_demo/ (and a blank label-check sheet
if there is none yet). The cache is reused only if this file and the training data
are unchanged since it was saved.

Needs: pandas numpy scikit-learn afinn  (+ kagglehub if no data/raw)
"""
import hashlib
import re
import sys
import importlib.metadata
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, cohen_kappa_score, confusion_matrix,
                             f1_score, precision_score,
                             recall_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

pd.set_option("display.width", 160)   # warnings are left ON so real problems stay visible

# =============================================================================
# SETTINGS  (every value the script uses is set here)
# =============================================================================
PROJECT_DIR = Path(__file__).resolve().parent
RAW_DIR = PROJECT_DIR / "data" / "raw"
OUT_DIR = PROJECT_DIR / "output" / "midterm_demo"
OUT_DIR.mkdir(parents=True, exist_ok=True)
KAGGLE_DATASET = "bwandowando/food-panda-restaurant-reviews"

BRAND = "Jollibee"
SEED = 42
TEST_FRACTION = 0.20
N_FOLDS = 5
LABELS = ["Negative", "Neutral", "Positive"]
SHORT_REVIEW_WORDS = 3          # fewer words -> flagged as short (kept)
SPAM_MIN_WORDS = 4              # identical texts this long -> copy-paste spam
MIN_REVIEWS_PER_BRANCH = 30     # smaller branches flagged, not deleted
RIDER_BLAME_MAX_STAR = 2        # rider score <= 2 -> complaint blamed on the rider
NGRAM_RANGES = [(1, 1), (2, 2), (3, 3), (1, 3)]
NOTABLE_LIFT, MIN_THEME_HITS = 1.3, 3

# Bisaya-only words (alphabetical): a review containing one is out of scope
# (English/Tagalog/Taglish only). Words shared with Tagalog are left out.
BISAYA_MARKERS = [
    "bitaw", "bugnaw", "daghan", "didto", "dili", "diri", "dugay", "gamay",
    "ganahan", "gyud", "imong", "jud", "kaau", "kaayo", "kaayong", "kaayu",
    "karon", "kuwang", "lami", "lamia", "naa", "ngano", "nganong", "nimo",
    "nindot", "pud", "unsa", "unya", "walay",
]

# Tagalog sentiment lexicon (Chen & Skiena 2014, Kaggle "Sentiment Lexicons for 81 Languages").
LEXICON_DIR = PROJECT_DIR / "81_lang_lexicon" / "sentiment-lexicons"
TL_POSITIVE_FILE = LEXICON_DIR / "positive_words_tl.txt"
TL_NEGATIVE_FILE = LEXICON_DIR / "negative_words_tl.txt"

# Manual label check: 99 random reviews (33 per class) labelled by hand from the text only.
LABEL_CHECK_PER_CLASS = 33
LABEL_SHEET = PROJECT_DIR / "output" / "02_dataset" / "label_check_sample_labeled.csv"


# =============================================================================
# Helper for presenting
# =============================================================================
def part(title):
    print(f"\n\n{'=' * 80}\n{title.upper()}\n{'=' * 80}")
    if "--pause" in sys.argv:
        input("[Enter] ")


# #############################################################################
# PART 1 - LOAD AND INSPECT THE RAW DATA
# #############################################################################
part("Part 1 - Load and inspect the raw data")

raw_dir = RAW_DIR
if not (RAW_DIR / "ph_reviews_2025.csv").exists():
    import kagglehub                                   # downloads once, then cached
    raw_dir = Path(kagglehub.dataset_download(KAGGLE_DATASET))
reviews = pd.read_csv(raw_dir / "ph_reviews_2025.csv", low_memory=False)
restos = pd.read_csv(raw_dir / "ph_restos_2025.csv", low_memory=False)

stars = pd.to_numeric(reviews["overall"], errors="coerce")
no_text = reviews["text"].isna() | (reviews["text"].astype(str).str.strip() == "")
print(f"  Source           : Kaggle {KAGGLE_DATASET}")
print(f"  Reviews          : {len(reviews):,} rows x {reviews.shape[1]} columns")
print(f"  Stores           : {len(restos):,} rows ({restos['StoreId'].nunique():,} unique StoreId)")
print(f"  Missing text     : {no_text.sum():,} ({no_text.mean():.1%})")
print(f"  Missing stars    : {stars.isna().sum():,}")
print(f"  Duplicated uuid  : {reviews.duplicated('uuid').sum():,}")
print(f"  Shared StoreId   : {restos.duplicated('StoreId', keep=False).sum():,} store rows")


def to_sentiment(s):
    """Target variable: 1-2 stars Negative, 3 Neutral, 4-5 Positive."""
    if pd.isna(s):
        return None
    return "Negative" if s <= 2 else "Neutral" if s == 3 else "Positive"


raw_share = stars.map(to_sentiment).value_counts(normalize=True).reindex(LABELS)
print("\n  Sentiment share (all brands): " + ", ".join(f"{k} {v:.1%}" for k, v in raw_share.items()))
print(f"  >> Always guessing '{raw_share.idxmax()}' gives {raw_share.max():.1%} accuracy,")
print("     so accuracy is misleading. We use macro-F1 (all three classes count equally).")



# #############################################################################
# PART 2 - PREPARE THE DATASET
# #############################################################################
part("Part 2 - Data preparation")


def clean_text(s):
    """Remove invisible Unicode characters and extra spaces (keeps case and emoji)."""
    if pd.isna(s):
        return ""
    s = re.sub(r"[\u200b\u200c\u200d\u200e\u200f\u2060\ufeff\u00ad]", "", str(s))   # zero-width chars, BOM, soft hyphen
    return re.sub(r"\s+", " ", s).strip()


steps = {"All reviews": len(reviews)}

# 1. Keep only Jollibee stores (store name starts with the brand). Duplicate StoreIds dropped.
restos["CompleteStoreName"] = restos["CompleteStoreName"].map(clean_text)
restos = restos.drop_duplicates(subset="StoreId", keep="first")
stores = restos[restos["CompleteStoreName"].str.match(rf"^\s*{BRAND}\b", case=False, na=False)].copy()
stores["Branch"] = stores["CompleteStoreName"].str.replace(rf"^\s*{BRAND}\s*[-–—]?\s*", "",
                                                           regex=True, flags=re.I).str.strip()
stores.loc[stores["Branch"] == "", "Branch"] = stores["CompleteStoreName"]

# 2. Join reviews to those stores, remove duplicated reviews.
df = reviews.merge(stores[["StoreId", "Branch", "City"]], on="StoreId", how="inner")
steps[f"Joined to a {BRAND} store"] = len(df)
df = df.drop_duplicates(subset="uuid", keep="first")
steps["Duplicate reviews removed"] = len(df)

# 3. Target variable from the star rating (reviews without stars cannot be labelled).
df["rating"] = pd.to_numeric(df["overall"], errors="coerce")
df = df[df["rating"].notna()].copy()
df["sentiment"] = df["rating"].map(to_sentiment)
steps["Has a star rating"] = len(df)

# 4. Flags (kept, not deleted): rider-blamed complaints and very short reviews.
df["rider_blamed"] = pd.to_numeric(df["rider"], errors="coerce") <= RIDER_BLAME_MAX_STAR
df["text_clean"] = df["text"].map(clean_text)
df["word_count"] = df["text_clean"].str.split().str.len()
df["is_short"] = df["word_count"] < SHORT_REVIEW_WORDS
df = df[df["text_clean"].str.len() > 0].copy()
steps["Has review text"] = len(df)
before_cleaning = df.copy()

# 5. Language scope: drop reviews containing a Bisaya-only word.
is_bisaya = df["text_clean"].str.contains(r"\b(?:" + "|".join(BISAYA_MARKERS) + r")\b", case=False)
df = df[~is_bisaya].copy()
steps["Bisaya reviews removed"] = len(df)

# 6. Copy-paste spam: identical long texts (>= 4 words). Short repeats like "good" are real opinions.
# (normalize() is defined in Part 3; it lowercases, removes URLs and squashes "soooo" -> "soo".)
# Finds web links.  "http" + optional "s" + "://" then \S+ (everything up to the next space),
#                   OR "www." then everything up to the next space.
#   "see https://foo.com/x ok" -> finds "https://foo.com/x"
_URL_RE = re.compile(r"https?://\S+|www\.\S+")

# Finds a character repeated 3+ times in a row.  (.) grabs any one character,
# \1 means "that same character again", {2,} means "2 or more more times".
#   "soooo good" -> finds "oooo"
_REPEAT_RE = re.compile(r"(.)\1{2,}")


def normalize(text):
    text = str(text).lower()
    text = _URL_RE.sub(" ", text)              # replace links with a space
    return _REPEAT_RE.sub(r"\1\1", text)       # keep only 2 copies: "soooo" -> "soo"


df["text_key"] = df["text_clean"].map(normalize).str.strip()
spam = (df["word_count"] >= SPAM_MIN_WORDS) & df.duplicated("text_key", keep="first")
df = df[~spam].copy()
steps[f"Spam removed (repeated, >= {SPAM_MIN_WORDS} words)"] = len(df)

# 7. Branches with too few reviews are flagged (their complaint rates would be unreliable).
store_counts = df.groupby(["StoreId", "Branch", "City"]).size()
usable_stores = store_counts[store_counts >= MIN_REVIEWS_PER_BRANCH].index.get_level_values("StoreId")
df["branch_usable"] = df["StoreId"].isin(usable_stores)
df = df.reset_index(drop=True)

# Part 7 compares branches by name, so every branch name must belong to exactly one store.
stores_per_name = df.groupby("Branch")["StoreId"].nunique()
if (stores_per_name > 1).any():
    raise SystemExit("These branch names belong to more than one store - rename them before "
                     f"the branch analysis: {list(stores_per_name[stores_per_name > 1].index)}")

print(f"  {BRAND} stores found: {len(stores)}\n")
for step, n in steps.items():
    print(f"    {step:<42} {n:>8,}")
share = df["sentiment"].value_counts().reindex(LABELS)
print(f"\n  Final dataset: {len(df):,} reviews | "
      + " | ".join(f"{k} {v:,} ({v / len(df):.1%})" for k, v in share.items()))
print(f"  Short reviews (kept, flagged): {df['is_short'].sum():,} | rider-blamed: {df['rider_blamed'].sum():,}")
compare = pd.DataFrame({"Before cleaning": before_cleaning["sentiment"].value_counts(normalize=True),
                        "After cleaning": df["sentiment"].value_counts(normalize=True)}).reindex(LABELS)
print(compare.round(3).to_string())
print(f"  Branches: {df['StoreId'].nunique()} ({df.loc[df.branch_usable, 'StoreId'].nunique()} "
      f"with >= {MIN_REVIEWS_PER_BRANCH} reviews)")

# Manual check of the star-rating labels: 99 reviews (33 per class) labelled by hand from
# the text only (star columns hidden while labelling).
# Stratified random sample: 33 random reviews from each star label, then all 99 rows are
# shuffled so the classes are mixed while labelling. The fixed SEED gives the same 99 every run.
label_sample = (df.groupby("sentiment").sample(n=LABEL_CHECK_PER_CLASS, random_state=SEED)
                  .sample(frac=1, random_state=SEED))

print("\n  Manual label check (star label vs. label from reading the text):")
if not LABEL_SHEET.exists():
    # First run only: write the blank sheet. An existing sheet is never overwritten.
    LABEL_SHEET.parent.mkdir(parents=True, exist_ok=True)
    (label_sample[["uuid", "Branch", "text_clean", "rating", "sentiment"]]
     .rename(columns={"sentiment": "star_label"})
     .assign(manual_label="", notes="")
     .to_csv(LABEL_SHEET, index=False, encoding="utf-8-sig"))
    print(f"    Wrote {len(label_sample)} random reviews to {LABEL_SHEET.name} - "
          "fill in manual_label and run again.")
else:
    sheet = pd.read_csv(LABEL_SHEET, encoding="utf-8-sig")
    same_sample = set(sheet["uuid"]) == set(label_sample["uuid"])
    print(f"    Stratified random sample: {LABEL_CHECK_PER_CLASS} per class, seed {SEED} | "
          f"labelled sheet matches this sample: {'yes' if same_sample else 'NO'}")
    manual = sheet["manual_label"].fillna("").astype(str).str.strip().str.capitalize()
    done = manual.isin(LABELS)
    if not done.all():
        print(f"    {done.sum()} of {len(sheet)} reviews labelled so far - finish the sheet to get the result.")
    else:
        star = sheet["star_label"]
        print(f"    {len(sheet)} reviews | agreement {(star == manual).mean():.1%} | "
              f"Cohen's kappa {cohen_kappa_score(star, manual, labels=LABELS):.2f} "
              "(0.41-0.60 moderate, 0.61-0.80 substantial)")
        by_class = (star == manual).groupby(star).mean().reindex(LABELS)
        print("    Agreement by star label: "
              + ", ".join(f"{k} {v:.0%}" for k, v in by_class.items()))
        print("    Rows = star label, columns = our label:")
        table = pd.crosstab(star, manual).reindex(index=LABELS, columns=LABELS, fill_value=0)
        print("    " + table.to_string().replace("\n", "\n    "))



# #############################################################################
# PART 3 - TEXT PREPROCESSING
# #############################################################################
part("Part 3 - Text preprocessing")

# Negation words are NEVER removed: "not good", "hindi masarap" flip the meaning.
NEGATIONS = frozenset({
    # English
    "arent", "cannot", "cant", "didnt", "doesnt", "dont", "isnt", "neither",
    "never", "no", "nobody", "none", "nor", "not", "nothing", "nowhere",
    "wasnt", "werent", "without", "wont",
    # Tagalog (hnd / wla: common Taglish spellings of hindi / wala)
    "di", "hindi", "hnd", "huwag", "wag", "wala", "walang", "wla",
})
TAGALOG_STOPWORDS = {
    "akin", "ako", "amin", "ang", "ano", "at", "atin", "ay", "ba", "daw",
    "din", "dito", "diyan", "doon", "dun", "e", "eh", "ikaw", "ito", "itong",
    "iyan", "iyon", "jan", "ka", "kami", "kasi", "kay", "kayo", "kc", "kina",
    "ko", "kung", "lahat", "lang", "lng", "mag", "may", "mga", "mo", "na",
    "naman", "namin", "nang", "natin", "ng", "nga", "ngayon", "ni", "nila",
    "nina", "ninyo", "niya", "nman", "nung", "nya", "nyo", "o", "opo", "pa",
    "pag", "pala", "para", "pero", "po", "raw", "rin", "sa", "sakin", "sayo",
    "si", "sila", "sina", "siya", "sya", "tapos", "tas", "tayo", "un", "ung",
    "yan", "yang", "yon", "yong", "yun", "yung",
}
STOPWORDS = frozenset((set(ENGLISH_STOP_WORDS) | TAGALOG_STOPWORDS) - NEGATIONS)

_APOS_RE = re.compile(r"['’`]")   # any apostrophe ' ’ ` -> removed, so "didn't" becomes "didnt"
# Invisible emoji add-ons (skin-tone colours, joiners), removed so 👍🏽 and 👍 count as the same.
# [ ... ] means "any ONE of these characters"; A-B inside it is a range.
_EMOJI_MODIFIERS_RE = re.compile(r"[\U0001F3FB-\U0001F3FF\ufe0e\ufe0f\u200d]")
# Unicode ranges where emoji live (smileys, hands, food, symbols ...).
_EMOJI = (
    r"\U0001F300-\U0001F5FF\U0001F600-\U0001F64F\U0001F680-\U0001F6FF"
    r"\U0001F900-\U0001F9FF\U0001FA70-\U0001FAFF\u2600-\u27bf\u2b50\u2b55"
)
# One token = a word OR a single emoji.
#   [a-z0-9ñ]+   one or more letters/digits in a row (+ means "one or more")  -> a word
#   |            OR
#   [{_EMOJI}]   exactly one emoji
#   "not good 😡😡" -> ["not", "good", "😡", "😡"]
_TOKEN_RE = re.compile(rf"[a-z0-9ñ]+|[{_EMOJI}]")


def tokenize(text):
    """Split into words and emoji, drop stopwords (but keep negations). No stemming."""
    text = _APOS_RE.sub("", text)
    text = _EMOJI_MODIFIERS_RE.sub("", text)
    return [t for t in _TOKEN_RE.findall(text) if t not in STOPWORDS]


print("  normalize(): lowercase, remove URLs, 'soooo' -> 'soo'")
print(f"  tokenize() : words + emoji, remove {len(STOPWORDS)} English/Tagalog stopwords,")
print(f"               but KEEP {len(NEGATIONS)} negation words")
print("  Not done on purpose: stemming (breaks Tagalog words), scaling (word counts and")
print("  TF-IDF need none), outlier removal (not meaningful for text).\n")
for text in df[df["word_count"].between(5, 20)].sample(3, random_state=SEED)["text_clean"]:
    print(f"  {text[:90]}\n     -> {tokenize(normalize(text))}")

tokens = df["text_clean"].map(lambda t: tokenize(normalize(t)))
has_negation = tokens.map(lambda ts: any(t in NEGATIONS for t in ts))
print(f"\n  Reviews where a negation word was kept: {has_negation.sum():,} ({has_negation.mean():.1%})")



# #############################################################################
# PART 4 - TRAIN / TEST SPLIT
# #############################################################################
part("Part 4 - Train / test split")

# Stratified: every class keeps the same share in train and test.
# Grouped by text_key: identical texts (e.g. many "good") stay on ONE side, so the
# model is never tested on a review it saw word-for-word in training.
splitter = StratifiedGroupKFold(n_splits=round(1 / TEST_FRACTION), shuffle=True, random_state=SEED)
train_idx, test_idx = next(splitter.split(df, df["sentiment"], groups=df["text_key"]))
train, test = df.iloc[train_idx].reset_index(drop=True), df.iloc[test_idx].reset_index(drop=True)
shared = set(train["text_key"]) & set(test["text_key"])

print(f"  Train {len(train):,} | Test {len(test):,} | identical texts in both: {len(shared)}")
balance = pd.DataFrame({"Train": train["sentiment"].value_counts(normalize=True),
                        "Test": test["sentiment"].value_counts(normalize=True)}).reindex(LABELS)
print(balance.round(3).to_string())
print("  >> The test set is put aside now and used only once, in Part 6.")



# #############################################################################
# PART 5 - EXPERIMENTS (5-fold cross-validation on the TRAINING set only)
# #############################################################################
part("Part 5 - Experiments: 24-configuration grid + extras + baselines")

MODELS = {   # class_weight="balanced" gives the rare Neutral/Negative classes more weight
    "MultinomialNB": lambda: MultinomialNB(alpha=1.0),
    "LogisticRegression": lambda: LogisticRegression(class_weight="balanced", max_iter=2000,
                                                     C=1.0, random_state=SEED),
    "LinearSVC": lambda: LinearSVC(class_weight="balanced", C=1.0, random_state=SEED),
}
WORD_CHAR_MODELS = {   # extra experiment (not part of the proposed grid)
    "MultinomialNB": lambda: MultinomialNB(alpha=0.5),
    "LogisticRegression": lambda: LogisticRegression(max_iter=2000, class_weight="balanced",
                                                     C=4.0, random_state=SEED),
    "LinearSVC": lambda: LinearSVC(class_weight="balanced", C=0.5, random_state=SEED),
}


def make_pipeline(vectorizer, ngram, model):
    """Vectorizer + classifier in one Pipeline: the vocabulary is learned from the
    training fold only, so no information leaks from the validation fold."""
    vec_class = CountVectorizer if vectorizer == "CountVectorizer" else TfidfVectorizer
    vec = vec_class(preprocessor=normalize, tokenizer=tokenize, token_pattern=None,
                    lowercase=False, ngram_range=ngram)
    return Pipeline([("vec", vec), ("clf", MODELS[model]())])


def make_word_char_pipeline(model):
    words = TfidfVectorizer(preprocessor=normalize, tokenizer=tokenize, token_pattern=None,
                            lowercase=False, ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    chars = TfidfVectorizer(analyzer="char_wb", preprocessor=normalize, ngram_range=(3, 5),
                            min_df=3, sublinear_tf=True)
    return Pipeline([("features", FeatureUnion([("word", words), ("char", chars)])),
                     ("clf", WORD_CHAR_MODELS[model]())])


# All candidates: name -> (group, factory)
candidates = {}
for vectorizer in ["CountVectorizer", "TfidfVectorizer"]:
    for ngram in NGRAM_RANGES:
        for model in MODELS:
            candidates[f"{vectorizer} {ngram} + {model}"] = (
                "Proposed grid", lambda v=vectorizer, n=ngram, m=model: make_pipeline(v, n, m))
for model in WORD_CHAR_MODELS:
    candidates[f"Word+Char TF-IDF + {model}"] = ("Extra (word+char)",
                                                 lambda m=model: make_word_char_pipeline(m))
candidates["Majority class (baseline)"] = ("Baseline",
                                           lambda: DummyClassifier(strategy="most_frequent"))


def read_word_list(path):
    return {w.strip().lower() for w in path.read_text(encoding="utf-8").splitlines() if w.strip()}


class LexiconBaseline:
    """Lexicon baseline: no training. Each known word has a score, and we add them up.

    How a review is scored:
      1. English words get their AFINN score, from -5 (very negative) to +5 (very positive).
         Example: good = +3, bad = -3.
      2. Only if tagalog=True: each word in the Tagalog POSITIVE list adds +1, and each
         word in the Tagalog NEGATIVE list adds -1. Example: masarap = +1, pangit = -1.
         Words AFINN already scored are skipped here, because the Tagalog lists also
         contain some English words ("good") and we must not count them twice.
      3. Total > 0 -> Positive,  total < 0 -> Negative,  total = 0 -> Neutral.

    Example with tagalog=True:  "good food, pero mabagal"
      good (+3, AFINN) + mabagal (-1, Tagalog list) = +2  -> Positive

    Known weaknesses (why this is only a baseline, not our final model):
      - Words missing from both lists count as 0 ("sarap" and "malamig" are not in them).
      - Tagalog negation is not handled: "hindi masarap" = hindi (-1) + masarap (+1) = 0
        -> Neutral, although it is clearly negative.
      - Mixed reviews often cancel out to 0 and get labelled Neutral.
    """

    # A word = one or more letters a-z (or ñ) in a row. Digits, spaces, punctuation and
    # emoji split words apart.   "ang sarap!! 10/10" -> ["ang", "sarap"]
    _WORD_RE = re.compile(r"[a-zñ]+")

    def __init__(self, tagalog=False):
        from afinn import Afinn
        self.afinn = Afinn(language="en", emoticons=False)
        self.afinn_words = set(self.afinn._dict)       # afinn has no public word list
        self.tl_pos = read_word_list(TL_POSITIVE_FILE) if tagalog else set()
        self.tl_neg = read_word_list(TL_NEGATIVE_FILE) if tagalog else set()

    def score(self, text):
        norm = normalize(text)
        all_words = self._WORD_RE.findall(norm)        # findall = list of every match
        words = [w for w in all_words if w not in self.afinn_words]
        tagalog = sum(w in self.tl_pos for w in words) - sum(w in self.tl_neg for w in words)
        return self.afinn.score(norm) + tagalog

    def fit(self, X, y):
        return self                                  # nothing to learn

    def predict(self, X):
        scores = [self.score(t) for t in X]
        return np.array(["Positive" if s > 0 else "Negative" if s < 0 else "Neutral" for s in scores])


candidates["AFINN lexicon (baseline)"] = ("Baseline", LexiconBaseline)
candidates["AFINN + Tagalog lexicon (baseline)"] = ("Baseline",
                                                    lambda: LexiconBaseline(tagalog=True))


def scores(y_true, y_pred):
    per_class = f1_score(y_true, y_pred, labels=LABELS, average=None, zero_division=0)
    return {"macro_f1": f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0),
            "precision": precision_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0),
            "recall": recall_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0),
            "accuracy": accuracy_score(y_true, y_pred),
            **{f"f1_{lab.lower()}": s for lab, s in zip(LABELS, per_class)}}


X_train = train["text_clean"].to_numpy()
y_train = train["sentiment"].to_numpy()
cache = OUT_DIR / "cv_results.csv"
cache_key_file = OUT_DIR / "cv_results.key"
# The cache is only valid for the exact inputs of the experiments: this file, the training
# data, the Tagalog lexicon files and the library versions. If any of them changes, the
# key changes and the experiments run again.
library_versions = [f"{pkg} {importlib.metadata.version(pkg)}"
                    for pkg in ("scikit-learn", "numpy", "pandas", "afinn")]
cache_key = hashlib.sha256("\n".join([Path(__file__).read_text(encoding="utf-8"),
                                      TL_POSITIVE_FILE.read_text(encoding="utf-8"),
                                      TL_NEGATIVE_FILE.read_text(encoding="utf-8"),
                                      *library_versions,
                                      *train["text_key"], *train["sentiment"]])
                           .encode("utf-8")).hexdigest()
cache_valid = (cache.exists() and cache_key_file.exists()
               and cache_key_file.read_text().strip() == cache_key)

if cache_valid and "--rerun-cv" not in sys.argv:
    cv = pd.read_csv(cache)
    print(f"  Loaded saved results from {cache.name} - code and data unchanged since they were "
          "saved (use --rerun-cv to run the experiments again)")
else:
    if cache.exists():
        print("  Saved results are out of date (code or data changed) - running the experiments.")
    # Same 5 folds for every candidate; identical texts stay in the same fold.
    folds = list(StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=SEED)
                 .split(X_train, y_train, groups=train["text_key"]))
    rows = []
    for i, (name, (group, factory)) in enumerate(candidates.items(), 1):
        start, fold_scores = time.perf_counter(), []
        for tr, va in folds:
            model = factory().fit(X_train[tr], y_train[tr])     # fresh model every fold
            fold_scores.append(scores(y_train[va], model.predict(X_train[va])))
        fold_scores = pd.DataFrame(fold_scores)
        rows.append({"config": name, "group": group,
                     **{f"{c}_mean": fold_scores[c].mean() for c in fold_scores},
                     "macro_f1_std": fold_scores["macro_f1"].std(),
                     "seconds": round(time.perf_counter() - start, 1)})
        print(f"  [{i:2d}/{len(candidates)}] {name:<50} macro-F1 {rows[-1]['macro_f1_mean']:.3f}")
    cv = pd.DataFrame(rows).sort_values("macro_f1_mean", ascending=False).reset_index(drop=True)
    cv.to_csv(cache, index=False)
    cache_key_file.write_text(cache_key)

# The final model is the best macro-F1 inside the PROPOSED grid only.
best_name = cv[cv["group"] == "Proposed grid"].iloc[0]["config"]
cv["selected"] = cv["config"] == best_name
cols = ["config", "group", "macro_f1_mean", "macro_f1_std", "accuracy_mean",
        "f1_negative_mean", "f1_neutral_mean", "f1_positive_mean"]
print(f"\n  Top 10 of {len(cv)} candidates (5-fold CV on training data):")
print(cv.head(10)[cols].to_string(index=False, float_format="{:.3f}".format))
print("\n  Baselines vs selected model:")
print(cv[(cv.group == "Baseline") | cv.selected][cols].to_string(index=False, float_format="{:.3f}".format))
print(f"\n  >> Selected: {best_name}")

grid = cv[cv["group"] == "Proposed grid"].copy()
grid[["features", "model"]] = grid["config"].str.split(" \\+ ", expand=True)
print("\n  Proposed grid, CV macro-F1 (features x model):")
print(grid.pivot(index="features", columns="model", values="macro_f1_mean").round(3).to_string())


# #############################################################################
# PART 6 - FINAL MODEL AND HELD-OUT TEST EVALUATION
# #############################################################################
part("Part 6 - Final model and test-set evaluation")

final_model = candidates[best_name][1]().fit(X_train, y_train)      # train on ALL training data
vec, clf = final_model.named_steps["vec"], final_model.named_steps["clf"]
print(f"  Model: {best_name}")
print(f"  Vectorizer: {type(vec).__name__}(ngram_range={vec.ngram_range}, preprocessor=normalize, "
      "tokenizer=tokenize)")
print(f"  Classifier: {clf}")
print(f"  Vocabulary learned from training data: {len(vec.vocabulary_):,} features")

# What the model learned: strongest words per class
weights = clf.coef_ if hasattr(clf, "coef_") else clf.feature_log_prob_ - clf.feature_log_prob_.mean(0)
words = vec.get_feature_names_out()
print("\n  Strongest words per class:")
print(pd.DataFrame({c: words[np.argsort(weights[i])[::-1][:8]]
                    for i, c in enumerate(clf.classes_)}).to_string(index=False))

# The test set is used here for the first and only time.
y_test = test["sentiment"].to_numpy()
y_pred = final_model.predict(test["text_clean"].to_numpy())
macro, acc = f1_score(y_test, y_pred, labels=LABELS, average="macro"), accuracy_score(y_test, y_pred)
majority = train["sentiment"].value_counts().idxmax()
base_acc = (y_test == majority).mean()
base_f1 = f1_score(y_test, np.full_like(y_test, majority), labels=LABELS, average="macro", zero_division=0)
cv_f1 = cv.loc[cv.selected, "macro_f1_mean"].iat[0]

print(f"\n  Test reviews: {len(test):,}")
print(f"  Test macro-F1 {macro:.3f}  (CV estimate {cv_f1:.3f})  |  accuracy {acc:.1%}")
print(f"  Majority baseline (always '{majority}'): accuracy {base_acc:.1%}, macro-F1 {base_f1:.3f}\n")
print(classification_report(y_test, y_pred, labels=LABELS, digits=3, zero_division=0))
correct = y_pred == y_test
short = test["is_short"].to_numpy()
print(f"  Accuracy on short reviews (<{SHORT_REVIEW_WORDS} words): {correct[short].mean():.1%} (n={short.sum():,})"
      f" | longer: {correct[~short].mean():.1%} (n={(~short).sum():,})")
print("\n  Example errors:")
for i in np.where(~correct)[0][:5]:
    print(f"    actual {y_test[i]:<8} predicted {y_pred[i]:<8} {test.at[i, 'text_clean'][:70]}")

cm = confusion_matrix(y_test, y_pred, labels=LABELS)
print("  Confusion matrix (rows = actual, columns = predicted):")
print(pd.DataFrame(cm, index=LABELS, columns=LABELS).to_string())


# #############################################################################
# PART 7 - COMPLAINT ANALYSIS
# #############################################################################
part("Part 7 - Complaint analysis")

# Complaint corpus: negative, not the rider's fault, from branches with enough reviews.
# A review whose rider rating is MISSING is kept (it is not marked rider-blamed); the
# check after the themes below shows whether those reviews look like hidden rider problems.
complaints = df[(df["sentiment"] == "Negative") & ~df["rider_blamed"] & df["branch_usable"]].copy()
complaints["rider_missing"] = pd.to_numeric(complaints["rider"], errors="coerce").isna()
print(f"  {len(complaints):,} complaints from {complaints['Branch'].nunique()} branches "
      f"({complaints['rider_missing'].sum():,} = {complaints['rider_missing'].mean():.0%} "
      "have no rider rating)")

# Level 1 - most frequent complaint terms (1-3 word phrases in >= 3 reviews).
GENERIC = {"order", "orders", "ordered", "ordering", "food", "foods", "jollibee", "jolibee",
           "jollibe", "jabee", "delivery", "deliver", "delivered", "foodpanda", "panda", "branch",
           "store", "restaurant", "meal", "meals", "item", "items", "time", "times", "got", "get",
           "just", "like", "really", "please", "pls", "plss", "sana", "ok", "okay", "ung", "nyo",
           "niyo", "po", "nag", "did", "does", "super", "sobrang", "ave"} | NEGATIONS
branch_words = {w for b in complaints["Branch"].unique() for w in tokenize(normalize(b))}


def is_useful_term(term):
    """Hide terms made only of generic words, emoji/numbers, or ending on a negation."""
    w = term.split()
    if not any(c.isalpha() for c in term) or (len(w) > 1 and w[-1] in NEGATIONS):
        return False
    return not all(x in GENERIC or x in branch_words for x in w)


counter = CountVectorizer(preprocessor=normalize, tokenizer=tokenize, token_pattern=None,
                          lowercase=False, ngram_range=(1, 3), min_df=3)
X = counter.fit_transform(complaints["text_clean"])
terms = pd.DataFrame({"term": counter.get_feature_names_out(), "reviews": (X > 0).sum(0).A1,
                      "count": X.sum(0).A1})
terms = terms[terms["term"].map(is_useful_term)].sort_values(["reviews", "count"], ascending=False).head(50)

# Level 2 - complaint themes found with keyword lists (English and Tagalog spellings).
#
# Each theme is a list of terms separated by commas or new lines. Simple rules:
#   late             the whole word "late" (not "latest")
#   forgot*          a word that STARTS with "forgot" (forgot, forgotten)
#   so/too/very      any one of these words
#   po?              an optional word ("wala po kasama" and "wala kasama" both match)
#   #                any number (2, 30)
#   ITEM             any food or extra in ITEMS below ("no gravy", "walang rice")
#   took so? long    words in a row, separated by spaces
ITEMS = """
    gravy, gravi, rice, kanin, kanon, kan-on, drink, fries, spaghetti, spag, sauce, ketchup,
    catsup, utensil, cutler, spoon, fork, tissue, straw, ice, ice cream, icecream, sundae, coke,
    float, toy, burger, yumburger, burger steak, burgersteak, chicken, chiken, nuggets, dessert,
    cheese, patty, pie, soup, macaroni, condiment, hotdog, pancake, iced tea
"""
NO = "no/wala/walang/wla"
THEMES = {
    "Missing item": f"""
        missing, kulang, incomplete, lack, lacking, forgot*, forget*, nakalimutan*, naiwan*,
        kulangan*, kompletohin*, kumpleto*, wala, no cutlery,
        {NO} po/pong/yung/ung/pa/pan/pang/na? ITEM,
        {NO} man lang ITEM,
        doesn't/doesnt/don't/dont/didn't/didnt have any/my? ITEM,
        only #/one/two/three,
        only got*/received*/delivered*/arrived*/came*,
        weren't/werent/wasn't/wasnt/not been? includ*,
        hindi/di/d/wala po? kasama*/kasali*/sinama*/naisama*,
        didn't/didnt/never receive*/include*/give*/get*/come*/arrive*,
        did not receive*/include*/give*/get*/come*/arrive*,
        not included/received/delivered/complete,
        hindi/di/wala dumating*/nakarating*/naibigay*/binigay*/kasama*/sinama*/nilagay*,
        never arrived/came
    """,
    "Wrong order": """
        wrong, mali, maling, incorrect, napalitan, pinalitan, instead of, not what i order*,
        different order*/item*/flavor*/size*,  ibang order*/item*/flavor*,
        didn't/didnt/don't/dont/never/not follow*,  did/do not follow*,
        hindi/di/wala sinunod*/sinusunod*/sinundan*,
        ignore/ignored my/the/our? request*/instruction*/note*,
        request, requested, requesting, note, noted, notes, asked for, specifically, sabi ko,
        thigh, thighs, breast, leg, legs, drumstick, drumsticks, paa, pecho, petcho,
        iba ang/yung/ung/pinadala/binigay/na,
        you/they served/sent/gave
    """,
    "Late delivery": """
        late, delay, delayed, delays, slow, sluggish, waited, waiting, hour, hours, minutes,
        tagal, antagal, angtagal, napakatagal, sobrangtagal, ang/an/napaka/sobrang tagal,
        matagal, natagalan, mabagal, bagal, pinaghintay*, hintay*,
        took so/too/very? long*,  so/too/very long,  long wait/time,  to/too long/loong,
        a/an/one/two/three hour/hours/hr/hrs/oras,
        too much time, took time, long/longer than/prep/preparing, estimated time
    """,
    "Cold food": """
        cold, malamig, lamig, lukewarm, luke warm, room temp*,
        not/hindi/di/wala na? hot/warm/mainit/init/inet
    """,
    "Food quality": """
        soggy, stale, undercooked, overcooked, raw, hilaw, burn, burnt, sunog, nangingitim*,
        matigas, tigas, hard, dry, dried, rubbery, oily, mamantika, mantika*, tasteless, bland,
        walang lasa*, matabang, tabang, salty, maalat, alat, panis*, spoil*, sira, sour, maasim,
        smell*, mabaho, baho, not fresh, reheat*, rancid, watery, bulok, expired, week/weeks old,
        disgusting, gross, yuck*, kadiri, not cooked*,
        taste/tastes/tasted/tasty bad*/weird*/off*/old*/funny*/different*/awful*/terrible*,
        pangit/panget ng/ang? lasa*,
        not/hindi/di tasty*/delicious*/masarap*/crispy*/crunchy*/malutong*
    """,
    "Small portion": """
        small, smaller, smallest, tiny, liit, maliit, napakaliit, apakaliit, angliit, ang liit,
        sobrang liit/maliit, konti, kaunti, onti, diet size, payat, portion, portions, serving,
        skinny, thin, quantity,
        back/rib/ribs/wing/wings/pakpak/likod part*,
        puro back*/pakpak*/wing*/likod*/rib*/buto*/bone*,
        all back/rib/ribs/wing/wings/bone/bones
    """,
    "Staff & service": """
        staff, crew, cashier, manager, rude, attitude, bastos, suplado, suplada, service,
        serbisyo, incompetent, unprofessional, careless*, pabaya, walang pakialam*/pake*,
        no/not response*/reply*/answer*, not answering,
        cancel, cancell, canceled, cancelled, canceling, cancelling,
        unavailable, out of stock, not available, notify*, notified*, coordinat*
    """,
    "Packaging": """
        packag*, spill, spilled, spills, spilling, spilt, tapon, natapon, tumapon, leak*, tagas,
        tumagas, container, containers, box, boxes, lid, lids, seal, sealed, crushed, squish*,
        nayupi, yupi, durog, sabog, nagkalat, messy, napisa, basa, wet, cup, cups, broken, seep*,
        lalagyan, karton
    """,
    "Hygiene": """
        hair, hairs, buhok, insect, insects, ipis, cockroach*, roach*, langgam, ant, ants, flies,
        fly, langaw, dirty, madumi, marumi, dumi, unsanitary, unhygienic, foreign object*/matter*,
        uod, worm, worms, mold*, amag, insekto*, bug, bugs
    """,
}
# A few patterns need "word ... (some characters) ... word", so they stay as regex.
# .{0,25} means "any 0 to 25 characters in between".
EXTRA_REGEX = {
    "Missing item": [r"\b(wala|hindi|di|d)\b.{0,25}\b(recieve|receive|natanggap)",
                     r"\b(\d+|isa)\s*(pcs?\s+)?lang\b"],
    "Wrong order": [r"\brequest(ed)?\b.{0,40}\b(but|pero|yet|instead)\b",
                    r"\binstructions?\b.{0,20}\b(not|ignored|wasn'?t)\b",
                    r"\b(i|we)\s+ordered\b.{0,40}\b(but|pero)\b.{0,30}"
                    r"\b(received|got|gave|served|sent|delivered|dumating|binigay|pinadala)"],
    "Late delivery": [r"\b\d+\s*(hours?|hrs?|oras|mins?|minutes)\b"],
}


def split_terms(text):
    """'a, b c,\\n d' -> ['a', 'b c', 'd']"""
    return [t.strip() for t in text.replace("\n", ",").split(",") if t.strip()]


def term_to_regex(term):
    """Turn one simple term (rules above) into a regular expression."""
    regex = r"\b"
    for i, slot in enumerate(term.split()):
        optional = slot.endswith("?")
        choices = []
        for word in slot.rstrip("?").split("/"):
            if word == "ITEM":
                choices.append(ITEM_REGEX)
            elif word == "#":
                choices.append(r"\d+\b")
            elif word.endswith("*"):
                choices.append(re.escape(word[:-1]))          # starts with ...
            else:
                choices.append(re.escape(word) + r"\b")      # whole word
        group = "(?:" + "|".join(choices) + ")"
        space = r"\s+" if i > 0 else ""
        regex += f"(?:{space}{group})?" if optional else space + group
    return regex


# Items match the start of a word, so "drink" also covers "drinks".
ITEM_REGEX = "|".join(term_to_regex(item + "*") for item in split_terms(ITEMS))

# Lowercase and squash elongations ("lateeee" -> "late"). Python's re is used (not .str
# methods) because pandas 3 string columns use a regex engine without back-references.
theme_text = complaints["text_clean"].map(lambda t: _REPEAT_RE.sub(r"\1", str(t).lower()))
for theme, terms_text in THEMES.items():
    patterns = [term_to_regex(t) for t in split_terms(terms_text)] + EXTRA_REGEX.get(theme, [])
    rx = re.compile("|".join(patterns))
    complaints[theme] = theme_text.map(lambda t, rx=rx: bool(rx.search(t)))

# Branch lift = branch theme rate / chain theme rate (1.0 = average, 2.0 = twice as common).
theme_names = list(THEMES)
chain_rate = complaints[theme_names].mean()
branch_hits = complaints.groupby("Branch")[theme_names].sum()
branch_size = complaints.groupby("Branch").size()
lift = branch_hits.div(branch_size, axis=0).div(chain_rate, axis=1)

priorities = []
for branch in lift.index:
    eligible = lift.loc[branch][branch_hits.loc[branch] >= MIN_THEME_HITS].sort_values(ascending=False)
    priorities.append({"Branch": branch, "complaints": branch_size[branch],
                       "top_issue": eligible.index[0] if len(eligible) else None,
                       "lift": eligible.iloc[0] if len(eligible) else np.nan,
                       "second_issue": eligible.index[1] if len(eligible) > 1 else None})
priorities = pd.DataFrame(priorities).sort_values(["lift", "complaints"], ascending=False)

print("\n  Top 15 complaint terms:")
print(terms.head(15)[["term", "reviews"]].to_string(index=False))
print("\n  Theme share of all complaints:")
print(chain_rate.sort_values(ascending=False).map("{:.1%}".format).to_string())
print(f"  (no theme matched: {(complaints[theme_names].sum(axis=1) == 0).mean():.1%})")

# Complaints without a rider rating are kept as branch complaints. If they were really
# rider problems, they would mention late delivery MORE often than rider-rated complaints.
print("\n  Do complaints WITHOUT a rider rating look like hidden rider problems?")
by_rider = complaints.groupby("rider_missing")[theme_names].mean().T
by_rider.columns = [{True: "No rider rating", False: "Rider rated 3-5"}[c] for c in by_rider.columns]
print(by_rider[["No rider rating", "Rider rated 3-5"]]
      .loc[["Late delivery", "Missing item", "Wrong order", "Cold food"]]
      .map("{:.1%}".format).to_string())
print("  >> If 'Late delivery' is not higher without a rider rating, keeping them is reasonable.")
print(f"\n  Branch priorities (notable = lift > {NOTABLE_LIFT} with >= {MIN_THEME_HITS} complaints):")
print(priorities.head(10).to_string(index=False, float_format="{:.2f}".format))
print(f"  >> {(priorities['lift'] > NOTABLE_LIFT).sum()} of {len(priorities)} branches have a notable "
      "issue: this tells each manager WHICH problem is unusually common at THEIR branch.")

print("\n  Theme lift for the 12 branches with the most complaints (1.0 = chain average):")
biggest = branch_size.sort_values(ascending=False).head(12).index
print(lift.loc[biggest].round(2).to_string())

# =============================================================================
# DASHBOARD EXPORTS
# =============================================================================
DASHBOARD_OUT = PROJECT_DIR / "output" / "midterm_demo"
DATASET_OUT = PROJECT_DIR / "output" / "02_dataset"
DASHBOARD_OUT.mkdir(parents=True, exist_ok=True)
DATASET_OUT.mkdir(parents=True, exist_ok=True)

# 1. Predictions used by the evaluation and review table
predictions = test[[
    "Branch", "rating", "sentiment", "text_clean", "is_short", "rider_blamed"
]].copy()
predictions["predicted"] = y_pred
predictions["review_date"] = pd.Timestamp("2025-04-18")

# Preserve a real date column if it exists in the source data
date_candidates = ["review_date", "date", "created_at", "at", "time"]
for column in date_candidates:
    if column in test.columns:
        predictions["review_date"] = test[column]
        break

predictions.to_csv(
    DASHBOARD_OUT / "predictions.csv",
    index=False,
    encoding="utf-8-sig",
)

# 2. CV results, including the columns required by app.py
dashboard_cv = cv.reset_index(drop=True).copy()
dashboard_cv["rank"] = dashboard_cv.index + 1
dashboard_cv["is_best"] = dashboard_cv["selected"].fillna(False)

if "vectorizer" not in dashboard_cv.columns:
    dashboard_cv["vectorizer"] = dashboard_cv["config"].str.split(" \\+ ").str[0]

if "ngram_range" not in dashboard_cv.columns:
    dashboard_cv["ngram_range"] = dashboard_cv["config"].str.extract(
        r"\((\d+, \d+)\)"
    )[0]

if "model" not in dashboard_cv.columns:
    dashboard_cv["model"] = dashboard_cv["config"].str.rsplit(" + ", n=1).str[-1]

dashboard_cv["note"] = dashboard_cv.get("note", "")
dashboard_cv.to_csv(
    DASHBOARD_OUT / "cv_results.csv",
    index=False,
    encoding="utf-8-sig",
)

# 3. Chain-wide and branch complaint terms
terms_chain = terms.copy()
terms_chain["n_reviews"] = terms_chain["reviews"]
terms_chain["pct_reviews"] = terms_chain["reviews"] / len(complaints)
terms_chain = terms_chain[["term", "n_reviews", "pct_reviews"]]
terms_chain.to_csv(
    DASHBOARD_OUT / "complaint_terms_chain.csv",
    index=False,
    encoding="utf-8-sig",
)

terms_branch_rows = []

for branch in complaints["Branch"].dropna().unique():
    branch_text = complaints.loc[
        complaints["Branch"] == branch,
        "text_clean",
    ]

    branch_counter = CountVectorizer(
        preprocessor=normalize,
        tokenizer=tokenize,
        token_pattern=None,
        lowercase=False,
        ngram_range=(1, 3),
        min_df=1,
    )

    matrix = branch_counter.fit_transform(branch_text)
    branch_terms = pd.DataFrame({
        "term": branch_counter.get_feature_names_out(),
        "n_reviews": (matrix > 0).sum(axis=0).A1,
    })
    branch_terms = branch_terms.sort_values(
        ["n_reviews"],
        ascending=False,
    ).head(50)
    branch_terms["Branch"] = branch
    terms_branch_rows.append(branch_terms)

terms_branch = pd.concat(terms_branch_rows, ignore_index=True)
terms_branch.to_csv(
    DASHBOARD_OUT / "complaint_terms_branch.csv",
    index=False,
    encoding="utf-8-sig",
)

# 4. Complaint themes by branch
theme_rows = []

for branch in branch_size.index:
    for theme in theme_names:
        theme_rows.append({
            "Branch": branch,
            "theme_label": theme,
            "chain_rate": chain_rate[theme],
            "rate": branch_hits.loc[branch, theme] / branch_size[branch],
            "lift": lift.loc[branch, theme],
            "n_hits": branch_hits.loc[branch, theme],
            "n_complaints": branch_size[branch],
            "notable": (
                lift.loc[branch, theme] > NOTABLE_LIFT
                and branch_hits.loc[branch, theme] >= MIN_THEME_HITS
            ),
        })

themes_branch = pd.DataFrame(theme_rows)
themes_branch.to_csv(
    DASHBOARD_OUT / "complaint_themes_branch.csv",
    index=False,
    encoding="utf-8-sig",
)

# 5. Branch complaint priorities
branch_priorities = []

for branch in lift.index:
    eligible = lift.loc[branch][
        branch_hits.loc[branch] >= MIN_THEME_HITS
    ].sort_values(ascending=False)

    top_issue = eligible.index[0] if len(eligible) else None
    top_lift = eligible.iloc[0] if len(eligible) else float("nan")
    top_two = eligible.index[:2].tolist()

    top_issue_hits = (
        branch_hits.loc[branch, top_issue]
        if top_issue is not None
        else 0
    )

    branch_priorities.append({
        "Branch": branch,
        "n_complaints": int(branch_size[branch]),
        "top_issue_1": top_issue,
        "top_issue_1_lift": top_lift,
        "top_issue_1_rate": (
            top_issue_hits / branch_size[branch]
            if top_issue is not None
            else 0
        ),
        "top_issue_2": top_two[1] if len(top_two) > 1 else None,
        "top_issue_2_lift": (
            eligible.iloc[1] if len(eligible) > 1 else float("nan")
        ),
        "share_of_chain_complaints": (
            branch_size[branch] / branch_size.sum()
        ),
    })

pd.DataFrame(branch_priorities).to_csv(
    DASHBOARD_OUT / "branch_priorities.csv",
    index=False,
    encoding="utf-8-sig",
)

# 6. Branch overview used by the branch-comparison tab
branch_summary = (
    df.groupby("Branch")
    .agg(
        n_reviews=("sentiment", "size"),
        n_negative=("sentiment", lambda values: (values == "Negative").sum()),
    )
    .reset_index()
)
branch_summary["pct_negative"] = (
    branch_summary["n_negative"] / branch_summary["n_reviews"]
)
usable = df.groupby("Branch")["branch_usable"].first()
branch_summary["usable"] = branch_summary["Branch"].map(usable)

branch_summary.to_csv(
    DATASET_OUT / "jollibee_branch_summary.csv",
    index=False,
    encoding="utf-8-sig",
)

print("\nDashboard files exported to:")
print(DASHBOARD_OUT)
print(DATASET_OUT)

# =============================================================================
# DASHBOARD EXPORT
# =============================================================================
DASHBOARD_OUT = PROJECT_DIR / "output" / "midterm_demo"
DATASET_OUT = PROJECT_DIR / "output" / "02_dataset"

DASHBOARD_OUT.mkdir(parents=True, exist_ok=True)
DATASET_OUT.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------
# 1. Predictions
# --------------------------------------------------------------------------
predictions = test[
    [
        "Branch",
        "rating",
        "sentiment",
        "text_clean",
        "is_short",
        "rider_blamed",
    ]
].copy()

predictions["predicted"] = y_pred
predictions["review_date"] = pd.Timestamp("2025-04-18")

date_candidates = [
    "review_date",
    "reviewDate",
    "date",
    "created_at",
    "timestamp",
    "at",
    "time",
]

for column in date_candidates:
    if column in test.columns:
        predictions["review_date"] = test[column].values
        break

predictions.to_csv(
    DASHBOARD_OUT / "predictions.csv",
    index=False,
    encoding="utf-8-sig",
)


# --------------------------------------------------------------------------
# 2. Cross-validation results
# --------------------------------------------------------------------------
dashboard_cv = cv.reset_index(drop=True).copy()

dashboard_cv["rank"] = dashboard_cv.index + 1
dashboard_cv["is_best"] = dashboard_cv["selected"].fillna(False)

if "config" not in dashboard_cv.columns:
    dashboard_cv["config"] = dashboard_cv.index.astype(str)

dashboard_cv["note"] = dashboard_cv.get("note", "")

# Derive model, vectorizer, and ngram range where needed.
if "model" not in dashboard_cv.columns:
    dashboard_cv["model"] = dashboard_cv["config"].apply(
        lambda value: str(value).rsplit(" + ", 1)[-1]
    )

if "vectorizer" not in dashboard_cv.columns:
    dashboard_cv["vectorizer"] = dashboard_cv["config"].apply(
        lambda value: str(value).split(" + ", 1)[0]
    )

if "ngram_range" not in dashboard_cv.columns:
    dashboard_cv["ngram_range"] = dashboard_cv["config"].apply(
        lambda value: (
            "(1, 1)" if "(1, 1)" in str(value)
            else "(2, 2)" if "(2, 2)" in str(value)
            else "(3, 3)" if "(3, 3)" in str(value)
            else "(1, 3)" if "(1, 3)" in str(value)
            else ""
        )
    )

dashboard_cv.to_csv(
    DASHBOARD_OUT / "cv_results.csv",
    index=False,
    encoding="utf-8-sig",
)


# --------------------------------------------------------------------------
# 3. Chain-wide complaint terms
# --------------------------------------------------------------------------
terms_chain = terms.copy()

terms_chain["n_reviews"] = terms_chain["reviews"]
terms_chain["pct_reviews"] = (
    terms_chain["reviews"] / len(complaints)
    if len(complaints) > 0
    else 0
)

terms_chain = terms_chain[
    ["term", "n_reviews", "pct_reviews"]
]

terms_chain.to_csv(
    DASHBOARD_OUT / "complaint_terms_chain.csv",
    index=False,
    encoding="utf-8-sig",
)


# --------------------------------------------------------------------------
# 4. Complaint terms for each branch
# --------------------------------------------------------------------------
terms_branch_rows = []

for branch in complaints["Branch"].dropna().unique():
    branch_complaints = complaints[
        complaints["Branch"] == branch
    ]

    branch_counter = CountVectorizer(
        preprocessor=normalize,
        tokenizer=tokenize,
        token_pattern=None,
        lowercase=False,
        ngram_range=(1, 3),
        min_df=1,
    )

    if len(branch_complaints) == 0:
        continue

    branch_matrix = branch_counter.fit_transform(
        branch_complaints["text_clean"]
    )

    branch_terms = pd.DataFrame({
        "term": branch_counter.get_feature_names_out(),
        "n_reviews": (branch_matrix > 0).sum(axis=0).A1,
    })

    branch_terms = branch_terms.sort_values(
        "n_reviews",
        ascending=False,
    ).head(50)

    branch_terms["Branch"] = branch
    terms_branch_rows.append(branch_terms)

if terms_branch_rows:
    terms_branch = pd.concat(
        terms_branch_rows,
        ignore_index=True,
    )
else:
    terms_branch = pd.DataFrame(
        columns=["Branch", "term", "n_reviews"]
    )

terms_branch.to_csv(
    DASHBOARD_OUT / "complaint_terms_branch.csv",
    index=False,
    encoding="utf-8-sig",
)


# --------------------------------------------------------------------------
# 5. Complaint themes by branch
# --------------------------------------------------------------------------
theme_rows = []

for branch in branch_size.index:
    for theme in theme_names:
        branch_rate = (
            branch_hits.loc[branch, theme] / branch_size[branch]
        )

        theme_lift = lift.loc[branch, theme]
        theme_hits = branch_hits.loc[branch, theme]

        theme_rows.append({
            "Branch": branch,
            "theme_label": theme,
            "chain_rate": chain_rate[theme],
            "rate": branch_rate,
            "lift": theme_lift,
            "n_hits": theme_hits,
            "n_complaints": branch_size[branch],
            "notable": (
                theme_lift > NOTABLE_LIFT
                and theme_hits >= MIN_THEME_HITS
            ),
        })

themes_branch = pd.DataFrame(theme_rows)

themes_branch.to_csv(
    DASHBOARD_OUT / "complaint_themes_branch.csv",
    index=False,
    encoding="utf-8-sig",
)


# --------------------------------------------------------------------------
# 6. Branch priorities
# --------------------------------------------------------------------------
branch_priorities = []

for branch in lift.index:
    eligible = lift.loc[branch][
        branch_hits.loc[branch] >= MIN_THEME_HITS
    ].sort_values(ascending=False)

    top_two = eligible.index[:2].tolist()

    top_issue = top_two[0] if len(top_two) > 0 else None
    top_issue_lift = (
        eligible.iloc[0]
        if len(eligible) > 0
        else float("nan")
    )

    top_issue_hits = (
        branch_hits.loc[branch, top_issue]
        if top_issue is not None
        else 0
    )

    second_issue = top_two[1] if len(top_two) > 1 else None
    second_issue_lift = (
        eligible.iloc[1]
        if len(eligible) > 1
        else float("nan")
    )

    second_issue_hits = (
        branch_hits.loc[branch, second_issue]
        if second_issue is not None
        else 0
    )

    branch_priorities.append({
        "Branch": branch,
        "n_complaints": int(branch_size[branch]),
        "top_issue_1": top_issue,
        "top_issue_1_lift": top_issue_lift,
        "top_issue_1_rate": (
            top_issue_hits / branch_size[branch]
            if top_issue is not None
            else 0
        ),
        "top_issue_2": second_issue,
        "top_issue_2_lift": second_issue_lift,
        "top_issue_2_rate": (
            second_issue_hits / branch_size[branch]
            if second_issue is not None
            else 0
        ),
        "share_of_chain_complaints": (
            branch_size[branch] / branch_size.sum()
            if branch_size.sum() > 0
            else 0
        ),
    })

branch_priorities = pd.DataFrame(branch_priorities)

branch_priorities.to_csv(
    DASHBOARD_OUT / "branch_priorities.csv",
    index=False,
    encoding="utf-8-sig",
)


# --------------------------------------------------------------------------
# 7. Branch summary
# --------------------------------------------------------------------------
branch_summary = (
    df.groupby("Branch")
    .agg(
        n_reviews=("sentiment", "size"),
        n_negative=("sentiment", lambda values: (values == "Negative").sum()),
    )
    .reset_index()
)

branch_summary["pct_negative"] = (
    branch_summary["n_negative"] / branch_summary["n_reviews"]
)

usable_by_branch = df.groupby("Branch")["branch_usable"].first()

branch_summary["usable"] = (
    branch_summary["Branch"]
    .map(usable_by_branch)
    .fillna(False)
)

branch_summary.to_csv(
    DATASET_OUT / "jollibee_branch_summary.csv",
    index=False,
    encoding="utf-8-sig",
)


print("\nDashboard files exported:")
print(DASHBOARD_OUT)
print(DATASET_OUT)