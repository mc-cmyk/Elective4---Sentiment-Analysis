"""Shared configuration for the ReviewLens dashboard."""

from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_DIR / "output"

PREDICTIONS_CSV = (
    OUTPUT_DIR / "midterm_demo" / "predictions.csv"
)

CV_RESULTS_CSV = (
    OUTPUT_DIR / "midterm_demo" / "cv_results.csv"
)

TERMS_CHAIN_CSV = (
    OUTPUT_DIR / "midterm_demo" / "complaint_terms_chain.csv"
)

TERMS_BRANCH_CSV = (
    OUTPUT_DIR / "midterm_demo" / "complaint_terms_branch.csv"
)

THEMES_BRANCH_CSV = (
    OUTPUT_DIR / "midterm_demo" / "complaint_themes_branch.csv"
)

BRANCH_PRIORITIES_CSV = (
    OUTPUT_DIR / "midterm_demo" / "branch_priorities.csv"
)

BRANCH_SUMMARY_CSV = (
    OUTPUT_DIR / "02_dataset" / "jollibee_branch_summary.csv"
)

NOTABLE_LIFT = 1.3