"""ReviewLens - pipeline.py: clean a new reviews CSV, predict, add to the dashboard data.

Use from the command line:   python pipeline.py new_reviews.csv
Use from the dashboard:      from pipeline import run_upload
"""
import re
import shutil
import sys
from datetime import datetime

import joblib
import pandas as pd

from complaints import rebuild_all
from config import OUTPUT_DIR, PREDICTIONS_CSV, PROJECT_DIR
from text_utils import BISAYA_MARKERS, clean_text, normalize, to_sentiment

BRAND = "Jollibee"
MIN_REVIEWS_PER_BRANCH = 30    # same numbers as midterm_demonstration_.py
RIDER_BLAME_MAX_STAR = 2
SHORT_REVIEW_WORDS = 3
SPAM_MIN_WORDS = 4
REQUIRED = ["StoreId", "uuid", "createdAt", "text", "overall"]

RESTOS_CSV = PROJECT_DIR / "data" / "raw" / "ph_restos_2025.csv"
MODEL_FILE = OUTPUT_DIR / "midterm_demo" / "final_model.joblib"
UPLOAD_LOG = OUTPUT_DIR / "upload_log.csv"
BACKUP_DIR = OUTPUT_DIR / "backups"
BISAYA_RE = re.compile(r"\b(?:" + "|".join(BISAYA_MARKERS) + r")\b", re.I)


def load_stores():
    """Jollibee stores only: StoreId, Branch, City (same rules as the main script)."""
    restos = pd.read_csv(RESTOS_CSV, low_memory=False)
    restos["CompleteStoreName"] = restos["CompleteStoreName"].map(clean_text)
    restos = restos.drop_duplicates(subset="StoreId", keep="first")
    stores = restos[restos["CompleteStoreName"].str.match(
        rf"^\s*{BRAND}\b", case=False, na=False)].copy()
    stores["Branch"] = stores["CompleteStoreName"].str.replace(
        rf"^\s*{BRAND}\s*[-–—]?\s*", "", regex=True, flags=re.I).str.strip()
    stores.loc[stores["Branch"] == "", "Branch"] = stores["CompleteStoreName"]
    stores["StoreId"] = stores["StoreId"].astype(str)
    return stores[["StoreId", "Branch", "City"]]


def load_master():
    master = pd.read_csv(PREDICTIONS_CSV, encoding="utf-8-sig")
    if "upload_id" not in master.columns:          # first time: old rows = upload 0
        master["upload_id"] = 0
        master["uploaded_at"] = "first load"
    return master


def process_upload(raw, master):
    """Clean the new CSV like the main script does, then predict. Returns (rows, report)."""
    missing = [c for c in REQUIRED if c not in raw.columns]
    if missing:
        raise ValueError("The CSV is missing these columns: " + ", ".join(missing))

    report = {"rows_in": len(raw)}
    df = raw.copy()
    df["uuid"] = df["uuid"].astype(str)
    df["StoreId"] = df["StoreId"].astype(str)

    def keep(name, mask):
        """Keep rows where mask is True; count how many were dropped, and why."""
        nonlocal df
        report[name] = int((~mask).sum())
        df = df[mask].copy()

    keep("repeated_in_file", ~df["uuid"].duplicated())
    keep("already_in_dashboard", ~df["uuid"].isin(master["uuid"].astype(str)))
    df = df.merge(load_stores(), on="StoreId", how="inner")
    report["not_a_jollibee_store"] = report["rows_in"] - report["repeated_in_file"] \
        - report["already_in_dashboard"] - len(df)

    df["rating"] = pd.to_numeric(df["overall"], errors="coerce")
    keep("no_star_rating", df["rating"].notna())
    df["sentiment"] = df["rating"].map(to_sentiment)

    rider = pd.to_numeric(df["rider"], errors="coerce") if "rider" in df else pd.Series(float("nan"), index=df.index)
    df["rider_blamed"] = rider <= RIDER_BLAME_MAX_STAR
    df["text_clean"] = df["text"].map(clean_text)
    df["word_count"] = df["text_clean"].str.split().str.len()
    df["is_short"] = df["word_count"] < SHORT_REVIEW_WORDS
    keep("no_text", df["text_clean"].str.len() > 0)
    keep("bisaya_language", ~df["text_clean"].str.contains(BISAYA_RE))

    # copy-paste spam: a long text that repeats inside the file or already exists
    key = df["text_clean"].map(normalize).str.strip()
    old_keys = set(master["text_clean"].astype(str).map(normalize).str.strip())
    spam = (df["word_count"] >= SPAM_MIN_WORDS) & (key.duplicated() | key.isin(old_keys))
    keep("copy_paste_spam", ~spam)

    if df.empty:
        report["rows_added"] = 0
        return df, report
    df["predicted"] = joblib.load(MODEL_FILE).predict(df["text_clean"].to_numpy())
    df["split"] = "new"
    df["branch_usable"] = True            # recomputed in add_to_master
    df["review_date"] = df["createdAt"].astype(str)
    cols = ["uuid", "StoreId", "Branch", "City", "rating", "sentiment", "text_clean",
            "is_short", "rider_blamed", "branch_usable", "predicted", "split", "review_date"]
    report["rows_added"] = len(df)
    return df[cols], report


def add_to_master(new_rows, master, source_name, report):
    """Append to predictions.csv (old rows kept) and write one line in the upload log."""
    upload_id = int(master["upload_id"].max()) + 1
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    if PREDICTIONS_CSV.exists():
        shutil.copy2(PREDICTIONS_CSV, BACKUP_DIR / f"predictions_before_upload_{upload_id}.csv")
    new_rows = new_rows.assign(upload_id=upload_id, uploaded_at=now)
    full = pd.concat([master, new_rows], ignore_index=True)
    sid = full["StoreId"].astype(str)
    full["branch_usable"] = sid.map(sid.value_counts()) >= MIN_REVIEWS_PER_BRANCH
    full.to_csv(PREDICTIONS_CSV, index=False, encoding="utf-8-sig")

    log = pd.DataFrame([{"upload_id": upload_id, "file": source_name, "uploaded_at": now,
                         **report}])
    if UPLOAD_LOG.exists():
        log = pd.concat([pd.read_csv(UPLOAD_LOG), log], ignore_index=True)
    log.to_csv(UPLOAD_LOG, index=False, encoding="utf-8-sig")
    return upload_id


def run_upload(raw, source_name="upload"):
    """One call for the dashboard: clean + predict + add. Returns the report dict."""
    master = load_master()
    new_rows, report = process_upload(raw, master)
    if new_rows.empty:
        report["upload_id"] = None
        return report
    report["upload_id"] = add_to_master(new_rows, master, source_name, report)
    rebuild_summaries()                    # complaint + branch files follow the new data
    return report


def rebuild_summaries():
    """Rebuild complaint themes, terms, priorities and branch summary from ALL reviews."""
    rebuild_all(load_master())


if __name__ == "__main__":
    if "--rebuild" in sys.argv:            # python pipeline.py --rebuild
        rebuild_summaries()
        print("Rebuilt complaint and branch files from all reviews.")
    for path in [a for a in sys.argv[1:] if not a.startswith("--")]:
        print(path, run_upload(pd.read_csv(path, low_memory=False), path))