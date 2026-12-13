# ReviewLens: Sentiment Analytics for Jollibee Foodpanda Reviews

## Users
Jollibee branch managers, who need to know which branches get negative reviews
and what those complaints are about, so they can fix the right problem first.

## Objectives
1. **Preprocessing:** normalize English, Tagalog and Taglish review text (Bisaya
   reviews are out of scope and dropped) without stemming, and keep negations
   ("hindi", "wala", "not") and emoji.
2. **Sentiment classification:** label each review Negative, Neutral or Positive
   from its text.
3. **Complaint extraction:** find the terms and themes behind branch-attributable
   complaints, and rank each branch's top issues against the chain average.
5. **Evaluation:** report cross-validated macro-F1, per-class scores and a confusion
   matrix against majority-class and AFINN baselines.

## Dataset
Kaggle [`bwandowando/food-panda-restaurant-reviews`](https://www.kaggle.com/datasets/bwandowando/food-panda-restaurant-reviews)
(version 13). It covers Foodpanda Philippines reviews from 2024-02-12 to
2025-04-18 for the Jollibee subset.

| File | Rows | Used for |
|---|---|---|
| `ph_reviews_2025.csv` | 212,005 | review text, `overall` and `rider` stars |
| `ph_restos_2025.csv`  | 12,409  | store name, city |

- **Labels from stars:** 1–2 → Negative, 3 → Neutral, 4–5 → Positive.
- **Jollibee subset:** 6,490 reviews from 35 branches; 6,287 after dropping 168
  Bisaya reviews and 35 near-duplicate spam reviews.
- **Split:** stratified 80/20 into train 5,029 and test 1,258, identical texts
  kept on one side.

Put the CSVs in `data/raw/`. This folder is read-only, and nothing writes to it.
If it is empty, the script downloads Kaggle's copy through `kagglehub`.
The Tagalog lexicon (Chen & Skiena, 2014) is read from `81_lang_lexicon/`.

## Run
```
pip install -r requirements.txt
python midterm_demonstration_.py              # ~2 min the first time
python midterm_demonstration_.py --pause      # stop between parts while presenting
python midterm_demonstration_.py --rerun-cv   # force the experiments to run again
```
`midterm_demonstration_.py` holds the whole process, in 8 parts:
1. Load and inspect the raw data
2. Prepare the dataset: Jollibee filter, star labels, drop Bisaya + near-duplicate
   spam, and the manual label check (`output/02_dataset/label_check_sample_labeled.csv`,
   99 hand-labelled reviews: agreement and Cohen's kappa)
3. Text preprocessing (normalize, tokenize, keep negations)
4. Stratified, text-grouped 80/20 split
5. Experiments: proposed 24-config grid (+3 extra word+char, AFINN, AFINN+Tagalog,
   majority baselines), 5-fold CV; final model = best macro-F1 of the 24
6. Final model and held-out test evaluation
7. Complaint terms, themes, rider-rating check and branch priorities
8. Limitations

Each part prints the numbers to present. All settings are in the SETTINGS section
at the top of the file. The experiment results are cached in `output/midterm_demo/`
and reused only while the script, training data, lexicon files and library
versions are unchanged.

Guides: `Code_Line_by_Line_Guide.pdf` (every line explained) and
`Libraries_Guide.pdf` (every library explained).

The Streamlit dashboard is available at `dashboard/app.py`.

## Dashboard CSV uploads

Run the dashboard with `streamlit run dashboard/app.py`, then choose **Upload a review CSV**.
The dashboard provides a downloadable template. Each row needs a branch name, review date,
star rating from 1 to 5, and review text. Column names can differ; the dashboard lets users
match their CSV columns before validating the file.

Uploaded-file sentiment is based on star ratings (1–2 Negative, 3 Neutral, 4–5 Positive).
This upload view provides sentiment summaries and a searchable review table; it does not run
the text-based model or the saved report's complaint-theme analysis. Invalid rows are reported
and block the upload rather than being silently skipped.
