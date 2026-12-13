"""Helpers for validating manager-uploaded review CSV files."""

import re
from typing import Mapping

import pandas as pd


FIELD_ALIASES = {
    "branch": ("branch", "branch_name", "store", "store_name", "location"),
    "review_date": ("review_date", "date", "created_at", "timestamp", "time"),
    "rating": ("rating", "overall", "stars", "star_rating"),
    "review_text": ("review_text", "text", "review", "comment", "comments", "feedback"),
}

TEMPLATE_CSV = "branch,review_date,rating,review_text\n"


def normalize_header(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value).strip().lower()).strip("_")


def suggested_columns(columns: list[str]) -> dict[str, str | None]:
    normalized = {normalize_header(column): column for column in columns}
    return {
        field: next((normalized[name] for name in aliases if name in normalized), None)
        for field, aliases in FIELD_ALIASES.items()
    }


def prepare_reviews(
    source: pd.DataFrame, mapping: Mapping[str, str | None]
) -> tuple[pd.DataFrame | None, list[str]]:
    errors = []
    selected = [mapping.get(field) for field in FIELD_ALIASES]

    missing = [field for field, column in zip(FIELD_ALIASES, selected) if column not in source]
    if missing:
        errors.append("Choose a CSV column for: " + ", ".join(missing) + ".")
    if len([column for column in selected if column is not None]) != len(set(selected)):
        errors.append("Each required field must use a different CSV column.")
    if errors:
        return None, errors

    reviews = pd.DataFrame({
        "Branch": source[mapping["branch"]].astype("string").str.strip(),
        "review_date": pd.to_datetime(
            source[mapping["review_date"]], format="mixed", errors="coerce", utc=True)
            .dt.tz_convert("Asia/Manila").dt.tz_localize(None),
        "rating": pd.to_numeric(source[mapping["rating"]], errors="coerce"),
        "text_clean": source[mapping["review_text"]].astype("string").str.strip(),
    })

    invalid = []
    invalid_dates = reviews["review_date"].isna()
    if invalid_dates.any():
        invalid.append(f"{int(invalid_dates.sum())} row(s) have a missing or invalid review date")

    invalid_ratings = reviews["rating"].isna() | ~reviews["rating"].between(1, 5)
    if invalid_ratings.any():
        invalid.append(f"{int(invalid_ratings.sum())} row(s) have a missing rating or a rating outside 1–5")

    empty_branches = reviews["Branch"].isna() | reviews["Branch"].eq("")
    if empty_branches.any():
        invalid.append(f"{int(empty_branches.sum())} row(s) have no branch name")

    empty_reviews = reviews["text_clean"].isna() | reviews["text_clean"].eq("")
    if empty_reviews.any():
        invalid.append(f"{int(empty_reviews.sum())} row(s) have no review text")

    if invalid:
        errors.extend(invalid)
        errors.append("Correct these rows in the CSV and upload it again. No rows were skipped.")
        return None, errors

    reviews["sentiment"] = pd.cut(
        reviews["rating"],
        bins=[0, 2, 3, 5],
        labels=["Negative", "Neutral", "Positive"],
        include_lowest=True,
    ).astype(str)
    reviews["is_short"] = reviews["text_clean"].str.split().str.len().lt(3)
    reviews["rider_blamed"] = False
    reviews["predicted"] = pd.NA
    return reviews, []
