"""ReviewLens - Part 3: Streamlit dashboard for Jollibee branch managers.

Reads the pipeline's results straight from ../output/<step>/ (paths in config.py).
Run after steps 02-06:
    streamlit run dashboard/app.py
"""
import sys
from pathlib import Path
import matplotlib.pyplot as plt
from wordcloud import STOPWORDS, WordCloud

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import (BRANCH_PRIORITIES_CSV, BRANCH_SUMMARY_CSV, CV_RESULTS_CSV,  # noqa: E402
                    NOTABLE_LIFT, OUTPUT_DIR, PREDICTIONS_CSV, TERMS_BRANCH_CSV,
                    TERMS_CHAIN_CSV, THEMES_BRANCH_CSV)

from pipeline import run_upload  # noqa: E402
from complaints import theme_rates  # noqa: E402

SENTIMENTS = ["Negative", "Neutral", "Positive"]
# Which column drives the overview charts: the star-rating label ("sentiment")
# or the model's reading of the text ("predicted").
SENTIMENT_COL = "sentiment"

# Status colours (red / amber / green) - always shown with a text label.
SENT_COLORS = {"Negative": "#d03b3b", "Neutral": "#fab219", "Positive": "#0ca30c"}
SENT_TINTS = {"Negative": "#f8d7d7", "Neutral": "#fdefc8", "Positive": "#d6f0d6"}
BLUE = "#2a78d6"
BLUE_RAMP = ["#f1f6fd", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
ORANGE_RAMP = ["#fde6da", "#f6b796", "#eb6834", "#b84a1f"]
MUTED = "#898781"

st.set_page_config(page_title="ReviewLens", page_icon="🔍", layout="wide")


# ------------------------------------------------------------------ data
def files_stamp():
    """Modification times of the output files - re-running the pipeline
    changes this, which invalidates the cached data on the next refresh."""
    return tuple(sorted((str(p), p.stat().st_mtime) for p in OUTPUT_DIR.rglob("*.csv")))


@st.cache_data
def load(stamp):
    needed = {
        PREDICTIONS_CSV: "python 05_evaluate.py",
        CV_RESULTS_CSV: "python 04_train_experiments.py",
        TERMS_CHAIN_CSV: "python 06_extract_complaints.py",
        TERMS_BRANCH_CSV: "python 06_extract_complaints.py",
        THEMES_BRANCH_CSV: "python 06_extract_complaints.py",
        BRANCH_PRIORITIES_CSV: "python 06_extract_complaints.py",
        BRANCH_SUMMARY_CSV: "python 02_build_dataset.py",
    }
    missing = [(p.name, cmd) for p, cmd in needed.items() if not p.exists()]
    if missing:
        return None, missing

    read = lambda p: pd.read_csv(p, encoding="utf-8-sig")
    reviews = read(PREDICTIONS_CSV)
    if "upload_id" not in reviews.columns:      # data from before any upload
        reviews["upload_id"], reviews["uploaded_at"] = 0, "first load"

    # Stored in UTC; branch managers think in Philippine time.
    reviews["review_date"] = (pd.to_datetime(reviews["review_date"], utc=True)
                              .dt.tz_convert("Asia/Manila").dt.tz_localize(None))
    reviews["month"] = reviews["review_date"].dt.to_period("M").dt.to_timestamp()
    data = {
        "reviews": reviews,
        "cv": read(CV_RESULTS_CSV),
        "terms_chain": read(TERMS_CHAIN_CSV),
        "terms_branch": read(TERMS_BRANCH_CSV),
        "themes": read(THEMES_BRANCH_CSV),
        "priorities": read(BRANCH_PRIORITIES_CSV),
        "branches": read(BRANCH_SUMMARY_CSV),
    }
    return data, []


def style_fig(fig, height):
    fig.update_layout(height=height, margin=dict(l=8, r=8, t=8, b=8),
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title=None),
                      hoverlabel=dict(font_size=13))
    fig.update_xaxes(showgrid=True, gridcolor="rgba(137,135,129,0.18)", zeroline=False)
    fig.update_yaxes(showgrid=False, zeroline=False)
    return fig


def bar_height(n_rows):
    return max(260, 26 * n_rows + 80)

# ------------------------------------------------------------------ export helpers
# Every st.dataframe table gets a CSV download button, and every chart/table is
# remembered so the sidebar can build one Excel file and one full HTML report.
import io
import re
from datetime import datetime

if not hasattr(st, "_rl_originals"):          # keep the real functions (patch only once)
    st._rl_originals = (st.subheader, st.plotly_chart, st.dataframe)
_st_subheader, _st_plotly_chart, _st_dataframe = st._rl_originals
_page = {"heading": "", "items": [], "n": 0}  # fresh on every rerun


def _export_frame(data, kwargs):
    """Table as the manager sees it: display column names, hidden columns removed."""
    df = getattr(data, "data", data).copy()          # a styled table keeps its data in .data
    cfg = kwargs.get("column_config") or {}
    if kwargs.get("column_order"):
        df = df[[c for c in kwargs["column_order"] if c in df.columns]]
    names = {}
    for col, conf in cfg.items():
        label = conf if isinstance(conf, str) else (conf or {}).get("label")
        if label and col in df.columns:
            names[col] = label
    for col in df.columns:                           # list cells (Tags) -> "Short review, Rider issue"
        if df[col].map(lambda v: isinstance(v, list)).any():
            df[col] = df[col].map(lambda v: ", ".join(v) if isinstance(v, list) else v)
    return df.rename(columns=names)


def _subheader(text, *args, **kwargs):
    _page["heading"] = str(text)
    return _st_subheader(text, *args, **kwargs)


def _plotly_chart(fig, *args, **kwargs):
    _page["items"].append(("chart", _page["heading"], fig))
    return _st_plotly_chart(fig, *args, **kwargs)


def _dataframe(data, *args, **kwargs):
    result = _st_dataframe(data, *args, **kwargs)
    df = _export_frame(data, kwargs)
    _page["n"] += 1
    heading = _page["heading"] or f"Table {_page['n']}"
    _page["items"].append(("table", heading, df))
    slug = re.sub(r"[^A-Za-z0-9]+", "_", heading).strip("_")[:40]
    st.download_button("Download this table (CSV)", df.to_csv(index=False).encode("utf-8-sig"),
                       file_name=f"ReviewLens_{slug}.csv", mime="text/csv",
                       key=f"dl_csv_{_page['n']}")
    return result


st.subheader, st.plotly_chart, st.dataframe = _subheader, _plotly_chart, _dataframe


def build_excel():
    buf = io.BytesIO()
    tables = [(h, df) for kind, h, df in _page["items"] if kind == "table"]
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        for i, (heading, df) in enumerate(tables, 1):
            df.to_excel(xw, sheet_name=f"{i}-{re.sub(r'[^A-Za-z0-9 ]', '', heading)[:25]}",
                        index=False)
    return buf.getvalue()


def build_html(subtitle, kpis):
    parts, first_chart = [], True
    for kind, heading, obj in _page["items"]:
        parts.append(f"<h2>{heading}</h2>")
        if kind == "chart":
            parts.append(obj.to_html(full_html=False, include_plotlyjs=first_chart))
            first_chart = False
        else:
            note = (f"<p class='note'>Showing the first 100 of {len(obj):,} rows. "
                    "The Excel file has everything.</p>") if len(obj) > 100 else ""
            parts.append(note + obj.head(100).to_html(index=False, border=0, na_rep="",
                                                      float_format=lambda x: f"{x:,.2f}"))
    css = ("body{font-family:Segoe UI,Arial,sans-serif;margin:32px auto;max-width:1100px;color:#222}"
           "h1{margin-bottom:0}h2{margin-top:36px;border-bottom:1px solid #ddd;padding-bottom:4px}"
           ".sub{color:#777;margin-top:4px}.kpi{display:flex;gap:32px;margin:20px 0}"
           ".kpi div{font-size:13px;color:#777}.kpi b{display:block;font-size:26px;color:#222}"
           "table{border-collapse:collapse;font-size:13px}th,td{padding:4px 10px;text-align:left;"
           "border-bottom:1px solid #eee}th{background:#f5f5f5}.note{color:#777;font-size:13px}")
    cards = "".join(f"<div>{label}<b>{value}</b></div>" for label, value in kpis)
    return (f"<!doctype html><html><head><meta charset='utf-8'><title>ReviewLens report</title>"
            f"<style>{css}</style></head><body><h1>ReviewLens report</h1>"
            f"<p class='sub'>{subtitle}</p><div class='kpi'>{cards}</div>{''.join(parts)}"
            "</body></html>")

data, missing = load(files_stamp())
if data is None:
    st.title("ReviewLens")
    st.error("Some result files are missing. Run these first, then refresh:")
    st.code("\n".join(sorted({cmd for _, cmd in missing if cmd})), language="bash")
    st.stop()

reviews, cv = data["reviews"], data["cv"]

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("Filters")
    all_branches = sorted(reviews["Branch"].unique())
    sel_branches = st.multiselect("Branch", all_branches, placeholder="All branches")
    d_min, d_max = reviews["review_date"].min().date(), reviews["review_date"].max().date()
    date_range = st.date_input("Date range", (d_min, d_max), min_value=d_min,
                               max_value=d_max, format="MM/DD/YYYY")
    sel_sent = st.multiselect("Sentiment", SENTIMENTS, default=SENTIMENTS)
    st.divider()
    st.subheader("Add new reviews")
    st.caption("Upload Foodpanda review CSV file(s). New reviews are added and old "
               "ones are kept. Reviews already in the dashboard are skipped.")
    up_key = f"upload_{st.session_state.get('up_n', 0)}"
    new_files = st.file_uploader(
        "Choose CSV file(s)",
        type="csv",
        accept_multiple_files=True,
        key=up_key,
    )

    upload_data = []

    if new_files:
        for f in new_files:
            try:
                raw = pd.read_csv(f, low_memory=False)
                upload_data.append((f.name, raw))

                with st.expander(f"Preview {f.name} — {len(raw):,} rows"):
                    st.caption(f"Columns: {', '.join(raw.columns)}")
                    st.dataframe(raw.head(10), hide_index=True)

            except Exception as err:
                st.error(f"Could not read {f.name}: {err}")

    if upload_data and st.button("Add to dashboard", type="primary"):
        msgs = []

        for file_name, raw in upload_data:
            try:
                rep = run_upload(raw, file_name)
                skipped = rep["rows_in"] - rep["rows_added"]
                msgs.append((
                    "success",
                    f"{file_name}: added {rep['rows_added']:,} new reviews "
                    f"({skipped:,} skipped)."
                ))
            except Exception as err:
                msgs.append(("error", f"{file_name}: {err}"))

        st.session_state["upload_msgs"] = msgs
        st.session_state["up_n"] = st.session_state.get("up_n", 0) + 1
        st.cache_data.clear()
        st.rerun()
    if upload_data and st.button(
        "Add to dashboard",
        type="primary",
        key="add_uploaded_reviews",
    ):
        msgs = []
        for f in new_files:
            try:
                rep = run_upload(pd.read_csv(f, low_memory=False), f.name)
                skipped = rep["rows_in"] - rep["rows_added"]
                msgs.append(("success", f"{f.name}: added {rep['rows_added']:,} new reviews "
                                        f"({skipped:,} skipped: already in dashboard, "
                                        "repeated, or out of scope)."))
            except Exception as err:
                msgs.append(("error", f"{f.name}: {err}"))
        st.session_state["upload_msgs"] = msgs
        st.session_state["up_n"] = st.session_state.get("up_n", 0) + 1
        st.cache_data.clear()
        st.rerun()
    for kind, text in st.session_state.pop("upload_msgs", []):
        getattr(st, kind)(text)
    show_dev = st.checkbox("Show developer tab (model check)", value=False)

branches_in_view = sel_branches or all_branches
start, end = (date_range if isinstance(date_range, tuple) and len(date_range) == 2
              else (d_min, d_max))
view = reviews[
    reviews["Branch"].isin(branches_in_view)
    & reviews["review_date"].dt.date.between(start, end)
    & reviews[SENTIMENT_COL].isin(sel_sent or SENTIMENTS)
]

st.title("ReviewLens")
st.caption(f"Jollibee Foodpanda reviews · {start:%b %d, %Y} – {end:%b %d, %Y} · "
           f"{'all branches' if not sel_branches else f'{len(sel_branches)} branch(es)'}")

with st.expander("How to read this dashboard"):
    st.markdown(
        "- **Negative / Neutral / Positive** come from the customer's stars: 1-2 = negative, 3 = neutral, 4-5 = positive.\n"
        "- **Complaint** = a negative review that is about the branch, not the delivery rider, at a branch with at least 30 reviews.\n"
        "- **Vs. average branch** (for example 2.0×) = how much more often an issue shows up here than at the average Jollibee branch. "
        f"Above {NOTABLE_LIFT}× is worth a look.\n"
        "- **pts** = percentage points. Going from 49% to 45% is -4 pts.\n"
        "- **Before vs after** compares two periods, for example before and after you add new reviews.")

tabs = st.tabs(["Overview", "Complaints", "Branches", "All reviews", "Before vs after"]
               + (["Model check (developers)"] if show_dev else []))
# ------------------------------------------------------------------ 1. overview
with tabs[0]:
    if view.empty:
        st.info("No reviews match these filters.")
    else:
        neg = view[view[SENTIMENT_COL] == "Negative"]
        top = neg["Branch"].value_counts()
        k1, k2, k3 = st.columns(3)
        k1.metric("Total reviews", f"{len(view):,}")
        k2.metric("Share of negative reviews", f"{len(neg) / len(view):.1%}",
                  help="Negative = 1 or 2 stars.")
        k3.metric("Most complained-about branch",
                  top.index[0] if len(top) else "—",
                  f"{top.iloc[0]} negative reviews" if len(top) else None,
                  delta_color="off", delta_arrow="off")

        left, right = st.columns([1, 2])
        with left:
            st.subheader("Overall sentiment")
            counts = view[SENTIMENT_COL].value_counts().reindex(SENTIMENTS).dropna()
            fig = go.Figure(go.Pie(
                labels=counts.index, values=counts.values, hole=0.62, sort=False,
                marker=dict(colors=[SENT_COLORS[s] for s in counts.index],
                            line=dict(color="white", width=2)),
                textinfo="percent", textposition="inside", insidetextorientation="horizontal",
                hovertemplate="%{label}: %{value:,} reviews (%{percent})<extra></extra>"))
            st.plotly_chart(style_fig(fig, 330))

        with right:
            st.subheader("Word cloud")
            st.caption("More frequently mentioned words appear larger. "
                       "Set the Sentiment filter to Negative to see complaint words.")

            review_text = view["text_clean"].dropna().astype(str)
            review_text = review_text[review_text.str.strip().ne("")]

            if review_text.empty:
                st.info("No review text matches these filters.")
            else:
                stopwords = set(STOPWORDS) | {
                    "jollibee", "foodpanda", "order", "ordered", "ordering",
                    "delivery", "delivered", "please", "thank", "thanks",
                    "food", "item", "items", "branch", "store", "rider", "app",
                }

                cloud = WordCloud(
                    width=1000,
                    height=500,
                    background_color="white",
                    stopwords=stopwords,
                    collocations=False,
                    max_words=100,
                    prefer_horizontal=0.9,
                ).generate(" ".join(review_text))

                fig, ax = plt.subplots(figsize=(12, 5))
                ax.imshow(cloud, interpolation="bilinear")
                ax.axis("off")
                st.pyplot(fig)
                plt.close(fig)
                 
        st.subheader("Monthly reviews by sentiment")
        st.caption(
            "Number of reviews each month, using the branch, date, and sentiment "
            "filters selected in the sidebar. Sentiment is based on star ratings."
        )

        sentiment_order = sel_sent or SENTIMENTS

        monthly = (
            view.groupby(["month", SENTIMENT_COL])
            .size()
            .unstack(fill_value=0)
            .reindex(columns=sentiment_order, fill_value=0)
        )

        # Include months with no matching reviews so the timeline stays continuous.
        months = pd.date_range(monthly.index.min(), monthly.index.max(), freq="MS")
        monthly = monthly.reindex(months, fill_value=0)

        monthly_long = (
            monthly.rename_axis("Month")
            .reset_index()
            .melt(
                id_vars="Month",
                var_name="Sentiment",
                value_name="Reviews",
            )
        )

        fig = px.line(
            monthly_long,
            x="Month",
            y="Reviews",
            color="Sentiment",
            markers=True,
            color_discrete_map={
                sentiment: SENT_COLORS[sentiment]
                for sentiment in sentiment_order
            },
            category_orders={"Sentiment": sentiment_order},
            labels={"Month": "", "Reviews": "Number of reviews"},
        )
        fig.update_xaxes(tickformat="%b %Y")
        fig.update_yaxes(rangemode="tozero")
        st.plotly_chart(style_fig(fig, 380), key="monthly_sentiment_chart")

        
        st.subheader("Sentiment by branch")
        st.caption("Branches sorted by share of negative reviews, highest at the top.")
        by_branch = (view.groupby(["Branch", SENTIMENT_COL]).size()
                     .unstack(fill_value=0).reindex(columns=SENTIMENTS, fill_value=0))
        by_branch["neg_pct"] = by_branch["Negative"] / by_branch[SENTIMENTS].sum(axis=1)
        order = by_branch.sort_values("neg_pct").index.tolist()
        long = by_branch.reset_index().melt(id_vars=["Branch", "neg_pct"], value_vars=SENTIMENTS,
                                            var_name="Sentiment", value_name="Reviews")
        fig = px.bar(long, y="Branch", x="Reviews", color="Sentiment", orientation="h",
                     color_discrete_map=SENT_COLORS, category_orders={"Branch": order[::-1],
                                                                      "Sentiment": SENTIMENTS},
                     custom_data=["neg_pct"], labels={"Branch": ""})
        fig.update_traces(marker_line_color="white", marker_line_width=1.5,
                          hovertemplate="<b>%{y}</b><br>%{fullData.name}: %{x} reviews"
                                        "<br>Negative share: %{customdata[0]:.0%}<extra></extra>")
        fig.update_yaxes(categoryorder="array", categoryarray=order)
        st.plotly_chart(style_fig(fig, bar_height(len(order))))

# ------------------------------------------------------------------ 2. complaints
with tabs[1]:
    n_complaints = int(data["priorities"]["n_complaints"].sum())
    st.caption(f"Based on all {n_complaints:,} negative reviews from {d_min:%b %Y} to {d_max:%b %Y}. "
               "The date and sentiment filters don't apply on this page; the branch filter does.")

    st.subheader("What customers complain about most")
    terms = data["terms_chain"].head(20).iloc[::-1]
    fig = px.bar(terms, x="n_reviews", y="term", orientation="h",
                 labels={"n_reviews": "Complaints mentioning it", "term": ""},
                 custom_data=["pct_reviews"])
    fig.update_traces(marker_color=BLUE,
                      hovertemplate="<b>%{y}</b><br>%{x} complaints (%{customdata[0]:.1%})<extra></extra>")
    st.plotly_chart(style_fig(fig, bar_height(20)))

    st.subheader("Each branch's top issue")
    st.caption(f"\"Vs. average branch\" compares how often an issue comes up at this branch "
               f"with all branches combined. Above {NOTABLE_LIFT}× is worth a look.")
    pri = data["priorities"]
    pri = pri[pri["Branch"].isin(branches_in_view)].copy()
    pri["top_issue_1_rate"] *= 100
    pri["top_issue_2_rate"] *= 100
    pri["share_of_chain_complaints"] *= 100
    st.dataframe(
        pri[["Branch", "n_complaints", "top_issue_1", "top_issue_1_lift", "top_issue_1_rate",
             "top_issue_2", "top_issue_2_lift", "share_of_chain_complaints"]],
        hide_index=True,
        column_config={
            "n_complaints": st.column_config.NumberColumn("Complaints"),
            "top_issue_1": "Top issue",
            "top_issue_1_lift": st.column_config.NumberColumn("Vs. average branch", format="%.1f×",
                                                              help="2.0× = this issue shows up twice as often here as at the average branch."),
            "top_issue_1_rate": st.column_config.NumberColumn("Share of this branch's complaints", format="%.0f%%"),
            "top_issue_2": "Second issue",
            "top_issue_2_lift": st.column_config.NumberColumn("Second issue vs. average branch", format="%.1f×"),
            "share_of_chain_complaints": st.column_config.NumberColumn("Share of all branches' complaints",
                                                                       format="%.1f%%"),
        })

    st.subheader("Top 5 issues for one branch")
    th_all = data["themes"]
    issue_opts = [b for b in branches_in_view if b in set(th_all["Branch"])]
    if issue_opts:
        pick_issue = st.selectbox("Branch", issue_opts, key="top5_branch",
                                  label_visibility="collapsed")
        top5 = (th_all[th_all["Branch"] == pick_issue]
                .sort_values("n_hits", ascending=False).head(5).copy())
        top5["rate"] *= 100
        st.dataframe(
            top5[["theme_label", "n_hits", "rate", "lift"]],
            hide_index=True,
            column_config={
                "theme_label": "Issue",
                "n_hits": st.column_config.NumberColumn("Complaints"),
                "rate": st.column_config.NumberColumn("Share of this branch's complaints", format="%.0f%%"),
                "lift": st.column_config.NumberColumn("Vs. average branch", format="%.1f×",
                                                    help="2.0× = twice as often as at the average branch."),
            })
    else:
        st.info("None of the selected branches have complaint records.")

    st.subheader("Common phrases at one branch")
    tb = data["terms_branch"]
    options = [b for b in branches_in_view if b in set(tb["Branch"])]
    if options:
        pick = st.selectbox("Branch", options, label_visibility="collapsed")
        bt = tb[tb["Branch"] == pick].head(15).iloc[::-1]
        if bt.empty:
            st.info("Not enough complaints at this branch to find repeated phrases.")
        else:
            fig = px.bar(bt, x="n_reviews", y="term", orientation="h",
                         labels={"n_reviews": "Complaints mentioning it", "term": ""})
            fig.update_traces(marker_color=BLUE,
                              hovertemplate="<b>%{y}</b><br>%{x} complaints<extra></extra>")
            fig.update_xaxes(tick0=0, dtick=1 if bt["n_reviews"].max() <= 10 else None)
            st.plotly_chart(style_fig(fig, bar_height(len(bt))))
    else:
        st.info("None of the selected branches have complaint records.")

# ------------------------------------------------------------------ 3. comparison
with tabs[2]:
    st.subheader("Complaint issues by branch")
    st.caption("Each cell: share of that branch's complaints mentioning the issue. "
               f"Orange cells come up more than {NOTABLE_LIFT}× as often as at the average branch "
               "(with at least 3 complaints). Same scope as the Complaint Summary page.")
    th = data["themes"][data["themes"]["Branch"].isin(branches_in_view)]
    if th.empty:
        st.info("None of the selected branches have complaint records.")
    else:
        theme_order = (data["themes"].groupby("theme_label")["chain_rate"].first()
                       .sort_values(ascending=False).index.tolist())
        branch_order = (th.groupby("Branch")["n_complaints"].first()
                        .sort_values(ascending=False).index.tolist())
        piv = lambda col: th.pivot(index="Branch", columns="theme_label", values=col) \
                            .reindex(index=branch_order, columns=theme_order)
        rate, lift, hits, notable = piv("rate") * 100, piv("lift"), piv("n_hits"), piv("notable")
        n_c = th.groupby("Branch")["n_complaints"].first().reindex(branch_order)
        custom = np.dstack([lift.values, hits.values,
                            np.repeat(n_c.values[:, None], len(theme_order), axis=1)])
        hover = ("<b>%{y}</b> · %{x}<br>%{z:.0f}% of complaints (%{customdata[1]:.0f} of "
                 "%{customdata[2]:.0f})<br>%{customdata[0]:.1f}× the average branch<extra></extra>")
        to_scale = lambda ramp: [[i / (len(ramp) - 1), c] for i, c in enumerate(ramp)]
        zmax = float(np.nanmax(rate.values))
        is_notable = notable.astype(bool).values
        labels = np.vectorize(lambda v: f"{v:.0f}%")(rate.values)
        # Two layers: blue for every cell, orange drawn over the notable ones.
        # Each layer labels only its own cells so the text never doubles up.
        fig = go.Figure()
        fig.add_trace(go.Heatmap(
            z=rate.values, x=theme_order, y=branch_order, customdata=custom,
            colorscale=to_scale(BLUE_RAMP), zmin=0, zmax=zmax, xgap=2, ygap=2,
            text=np.where(is_notable, "", labels), texttemplate="%{text}", hovertemplate=hover,
            colorbar=dict(title="% of complaints", ticksuffix="%", thickness=12)))
        fig.add_trace(go.Heatmap(
            z=np.where(is_notable, rate.values, np.nan), x=theme_order, y=branch_order,
            customdata=custom, colorscale=to_scale(ORANGE_RAMP), zmin=0, zmax=zmax,
            xgap=2, ygap=2, text=np.where(is_notable, labels, ""), texttemplate="%{text}",
            hovertemplate=hover, showscale=False))
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(side="top", showgrid=False)
        st.plotly_chart(style_fig(fig, max(320, 28 * len(branch_order) + 90)))

    st.subheader("Negative reviews by branch")
    bs = data["branches"][data["branches"]["Branch"].isin(branches_in_view)].copy()
    chain_neg = data["branches"]["n_negative"].sum() / data["branches"]["n_reviews"].sum()
    st.caption(f"All reviews. The line marks the average of all branches "
               f"({chain_neg:.0%}). Branches with fewer than 30 reviews are greyed out.")
    bs = bs.sort_values("pct_negative")
    bs["label"] = np.where(bs["usable"], "Enough reviews", "Fewer than 30 reviews")
    fig = px.bar(bs, x="pct_negative", y="Branch", orientation="h", color="label",
                 color_discrete_map={"Enough reviews": BLUE, "Fewer than 30 reviews": "#c3c2b7"},
                 custom_data=["n_negative", "n_reviews"],
                 labels={"pct_negative": "Share of negative reviews", "Branch": "", "label": ""})
    fig.update_traces(hovertemplate="<b>%{y}</b><br>%{x:.0%} negative "
                                    "(%{customdata[0]} of %{customdata[1]})<extra></extra>")
    fig.update_yaxes(categoryorder="array", categoryarray=bs["Branch"].tolist())
    fig.update_xaxes(tickformat=".0%", range=[0, 1])
    fig.add_vline(x=chain_neg, line_color=MUTED, line_width=1.5,
                  annotation_text=f"All-branch average {chain_neg:.0%}", annotation_position="bottom right",
                  annotation_font_color=MUTED)
    fig.update_layout(showlegend=not bs["usable"].all())
    st.plotly_chart(style_fig(fig, bar_height(len(bs))))

# ------------------------------------------------------------------ 4. reviews
with tabs[3]:
    st.subheader("All reviews")
    query = st.text_input("Search reviews", placeholder="e.g. gravy, malamig, late")
    table = view
    if query:
        table = table[table["text_clean"].str.contains(query, case=False, regex=False, na=False)]
    st.caption(f"{len(table):,} reviews · click a column header to sort")
    if not table.empty:
        shown = pd.DataFrame({
            "Branch": table["Branch"],
            "Date": table["review_date"],
            "Rating": table["rating"],
            "Sentiment": table["sentiment"],
            "Predicted": table["predicted"],
            "Tags": [[t for t, on in (("Short review", s), ("Rider issue", r)) if on]
                     for s, r in zip(table["is_short"], table["rider_blamed"])],
            "Review": table["text_clean"],
        }).sort_values("Date", ascending=False)
        paint = lambda v: (f"background-color: {SENT_TINTS[v]}; color: #0b0b0b"
                           if v in SENT_TINTS else "")
        st.dataframe(
            shown.style.map(paint, subset=["Sentiment", "Predicted"]),
            hide_index=True, height=560,
            column_config={
                "Date": st.column_config.DatetimeColumn("Date", format="MMM D, YYYY h:mm A"),
                "Rating": st.column_config.NumberColumn("Rating", format="%d ★"),
                "Sentiment": st.column_config.TextColumn(
                    "From stars", help="Negative = 1-2 stars, Neutral = 3, Positive = 4-5"),
                "Predicted": st.column_config.TextColumn(
                    "From the text", help="What ReviewLens understood from the words of the review"),
                "Review": st.column_config.TextColumn("Review text"),
                "Tags": st.column_config.ListColumn(
                    "Tags", help="Short review: under 3 words. Rider issue: complaint is "
                                 "about the delivery rider, not the branch."),
            })

# ------------------------------------------------------------------ 6. compare
with tabs[4]:
    st.subheader("Compare two periods")
    st.caption("See what changed: for example before and after you added new reviews. "
               "The branch filter applies; the date and sentiment filters do not. "
               "\"pts\" means percentage points: 49% to 45% is -4 pts.")
    pool = reviews[reviews["Branch"].isin(branches_in_view)]
    modes = ["New upload vs. everything before it", "Two date ranges"]
    mode = st.radio("Compare", modes, horizontal=True, label_visibility="collapsed")
    before = after = None
    if mode == modes[0]:
        uploads = sorted(int(u) for u in reviews["upload_id"].unique() if u > 0)
        if not uploads:
            st.info("No uploads yet. Add a CSV in the sidebar, then come back here.")
        else:
            def upload_label(u):
                when = reviews.loc[reviews["upload_id"] == u, "uploaded_at"].iloc[0]
                n = int((reviews["upload_id"] == u).sum())
                return f"Upload {u} · {n:,} reviews · added {when}"
            pick_up = st.selectbox("Which upload?", uploads[::-1], format_func=upload_label)
            before = pool[pool["upload_id"] < pick_up]
            after = pool[pool["upload_id"] == pick_up]
            names = ("before this upload", "this upload")
    else:
        mid = d_min + (d_max - d_min) / 2
        ca, cb = st.columns(2)
        ra = ca.date_input("Earlier period", (d_min, mid), min_value=d_min, max_value=d_max,
                           format="MM/DD/YYYY", key="cmp_a")
        rb = cb.date_input("Later period", (mid, d_max), min_value=d_min, max_value=d_max,
                           format="MM/DD/YYYY", key="cmp_b")
        if len(ra) == 2 and len(rb) == 2:
            day = pool["review_date"].dt.date
            before = pool[day.between(*ra)]
            after = pool[day.between(*rb)]
            names = ("earlier period", "later period")

    if before is not None:
        if before.empty or after.empty:
            st.warning("One of the two periods has no reviews. Pick other dates or another upload.")
        else:
            neg_b, neg_a = (before["sentiment"] == "Negative").mean(), (after["sentiment"] == "Negative").mean()
            k1, k2, k3 = st.columns(3)
            k1.metric("Share of negative reviews", f"{neg_a:.1%}",
                      f"{(neg_a - neg_b) * 100:+.1f} pts vs {names[0]}", delta_color="inverse")
            k2.metric("Average rating", f"{after['rating'].mean():.2f} ★",
                      f"{after['rating'].mean() - before['rating'].mean():+.2f} vs {names[0]}")
            k3.metric("Reviews in " + names[1], f"{len(after):,}",
                      f"{len(before):,} in {names[0]}", delta_color="off", delta_arrow="off")

            st.subheader("Which branches got better or worse?")
            st.caption("Share of negative reviews per branch. Branches with fewer than 10 reviews "
                       "in either period are left out of the change, because the number is not reliable.")
            agg = lambda d: d.groupby("Branch").agg(n=("sentiment", "size"),
                                                    neg=("sentiment", lambda v: (v == "Negative").mean()))
            cmp = agg(before).join(agg(after), how="outer", lsuffix="_b", rsuffix="_a").reset_index()
            ok = (cmp["n_b"] >= 10) & (cmp["n_a"] >= 10)
            cmp["change"] = np.where(ok, (cmp["neg_a"] - cmp["neg_b"]) * 100, np.nan)
            cmp["neg_b"] *= 100
            cmp["neg_a"] *= 100
            cmp = cmp.sort_values("change", ascending=False, na_position="last")
            shown = cmp.dropna(subset=["change"])
            if not shown.empty:
                shown = shown.assign(Result=np.where(shown["change"] > 0, "More negative", "Less negative"))
                fig = px.bar(shown.sort_values("change"), x="change", y="Branch", orientation="h",
                             color="Result", labels={"change": "Change in negative share (pts)", "Branch": ""},
                             color_discrete_map={"More negative": SENT_COLORS["Negative"],
                                                 "Less negative": SENT_COLORS["Positive"]})
                st.plotly_chart(style_fig(fig, bar_height(len(shown))))
            st.dataframe(
                cmp[["Branch", "n_b", "neg_b", "n_a", "neg_a", "change"]], hide_index=True,
                column_config={
                    "n_b": st.column_config.NumberColumn(f"Reviews ({names[0]})"),
                    "neg_b": st.column_config.NumberColumn(f"Negative ({names[0]})", format="%.0f%%"),
                    "n_a": st.column_config.NumberColumn(f"Reviews ({names[1]})"),
                    "neg_a": st.column_config.NumberColumn(f"Negative ({names[1]})", format="%.0f%%"),
                    "change": st.column_config.NumberColumn("Change (pts)", format="%+.1f"),
                })

            st.subheader("What are customers complaining about now?")
            rb_, nb_ = theme_rates(before)
            ra_, na_ = theme_rates(after)
            st.caption(f"Share of complaints that mention each issue "
                       f"({nb_:,} complaints {names[0]}, {na_:,} complaints {names[1]}). "
                       "Complaints = negative reviews that are not the rider's fault.")
            themes_cmp = pd.DataFrame({"Issue": rb_.index, "b": rb_.values * 100, "a": ra_.values * 100})
            themes_cmp["change"] = themes_cmp["a"] - themes_cmp["b"]
            st.dataframe(
                themes_cmp.sort_values("change", ascending=False), hide_index=True,
                column_config={
                    "b": st.column_config.NumberColumn(f"% ({names[0]})", format="%.0f%%"),
                    "a": st.column_config.NumberColumn(f"% ({names[1]})", format="%.0f%%"),
                    "change": st.column_config.NumberColumn("Change (pts)", format="%+.1f"),
                })

# ------------------------------------------------------------------ export (sidebar)
with st.sidebar:
    st.divider()
    _st_subheader("Export")
    st.caption("Builds an Excel file with every table, and one report page with every "
               "chart and table, using the filters you have now.")
    if st.button("Prepare report files"):
        scope = "all branches" if not sel_branches else ", ".join(sel_branches)
        stamp = datetime.now().strftime("%Y-%m-%d_%H%M")
        kpis = ([("Reviews", f"{len(view):,}"),
                 ("Share of negative reviews", f"{(view[SENTIMENT_COL] == 'Negative').mean():.1%}"),
                 ("Average rating", f"{view['rating'].mean():.2f} ★")] if not view.empty else [])
        st.session_state["report"] = {
            "stamp": stamp, "excel": build_excel(),
            "html": build_html(f"{scope} · {start:%b %d, %Y} – {end:%b %d, %Y} · made {stamp}", kpis)}
    if "report" in st.session_state:
        rep = st.session_state["report"]
        st.caption(f"Ready ({rep['stamp']}). Press the button again after changing filters.")
        st.download_button("Download Excel (all tables)", rep["excel"],
                           file_name=f"ReviewLens_tables_{rep['stamp']}.xlsx",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        st.download_button("Download full report (HTML)", rep["html"].encode("utf-8"),
                           file_name=f"ReviewLens_report_{rep['stamp']}.html", mime="text/html")
            

# ------------------------------------------------------------------ developer tab (last on purpose,
# so its tables are not in the manager's export)
if not show_dev:
    st.stop()
# ------------------------------------------------------------------ 5. evaluation
with tabs[5]:
    st.caption("Developer view: how the sentiment model was chosen and how well it does. "
               "Uses the full held-out test set; the sidebar filters don't apply here.")
    best = cv[cv["is_best"]].iloc[0]
    test_rows = reviews[reviews["split"] == "test"]
    y, p = test_rows["sentiment"], test_rows["predicted"]    
    acc = (y == p).mean()
    majority = (y == y.value_counts().idxmax()).mean()
    per_class = []
    for c in SENTIMENTS:
        tp = ((p == c) & (y == c)).sum()
        prec = tp / max((p == c).sum(), 1)
        rec = tp / max((y == c).sum(), 1)
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per_class.append({"Class": c, "Precision": prec, "Recall": rec, "F1": f1})
    per_class = pd.DataFrame(per_class)

    m1, m2, m3, m4 = st.columns([1.7, 1.2, 1, 1.2])
    m1.metric("Selected model", f"{best['model']}", f"{best['vectorizer']} {best['ngram_range']}",
              delta_color="off", delta_arrow="off")
    m2.metric("CV macro-F1", f"{best['macro_f1_mean']:.3f}", f"± {best['macro_f1_std']:.3f} across folds",
              delta_color="off", delta_arrow="off")
    m3.metric("Test macro-F1", f"{per_class['F1'].mean():.3f}")
    m4.metric("Test accuracy", f"{acc:.1%}", f"{(acc - majority) * 100:+.1f} pts vs majority baseline")
    st.info(f"**Majority-class baseline is {majority:.1%}** (always predicting "
            f"{y.value_counts().idxmax()}). Macro-F1 is the selection metric because it weights "
            "the small Neutral class equally. The final model is the best of the proposed "
            "24-configuration grid; Word+Char rows are extra experiments shown for comparison.")

    st.subheader(f"All {len(cv)} configurations (5-fold cross-validation)")
    cols = {"rank": "Rank", "config": "Configuration", "macro_f1_mean": "Macro-F1",
            "macro_f1_std": "± std", "macro_precision_mean": "Precision",
            "macro_recall_mean": "Recall", "accuracy_mean": "Accuracy",
            "f1_negative_mean": "F1 Negative", "f1_neutral_mean": "F1 Neutral",
            "f1_positive_mean": "F1 Positive", "note": "Note"}
    cols = {k: v for k, v in cols.items() if k in cv.columns}
    cv_show = cv[list(cols) + ["is_best"]].rename(columns=cols)
    if "Note" in cv_show:
        cv_show["Note"] = cv_show["Note"].fillna("")
    highlight = lambda row: (["background-color: #cde2fb; color: #0b0b0b; font-weight: 600"]
                             * len(row) if row["is_best"] else [""] * len(row))
    st.dataframe(cv_show.style.apply(highlight, axis=1).format(precision=3),
                 hide_index=True, height=35 * (len(cv_show) + 1) + 3,
                 column_order=list(cols.values()))
    afinn_note = cv.loc[cv["vectorizer"] == "AFINN lexicon", "note"]
    if len(afinn_note):
        st.caption(f"AFINN baseline: {afinn_note.iloc[0]} Many Taglish reviews contain no AFINN "
                   "word at all and score 0, which defaults them to Neutral.")

    left, right = st.columns(2)
    with left:
        st.subheader("Confusion matrix (test set)")
        cm = pd.crosstab(y, p).reindex(index=SENTIMENTS, columns=SENTIMENTS, fill_value=0)
        row_pct = cm.div(cm.sum(axis=1), axis=0)
        cell_text = [[f"{n}<br>({r:.0%})" for n, r in zip(nr, rr)]
                     for nr, rr in zip(cm.values, row_pct.values)]
        fig = go.Figure(go.Heatmap(
            z=cm.values, x=[f"Predicted {s}" for s in SENTIMENTS],
            y=[f"Actual {s}" for s in SENTIMENTS], text=cell_text,
            colorscale=[[i / (len(BLUE_RAMP) - 1), c] for i, c in enumerate(BLUE_RAMP)],
            xgap=2, ygap=2, texttemplate="%{text}", textfont_size=14,
            hovertemplate="%{y} → %{x}: %{z} reviews<extra></extra>",
            showscale=False))
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(side="top", showgrid=False)
        st.plotly_chart(style_fig(fig, 360))
    with right:
        st.subheader("Per-class precision, recall, F1")
        pc_long = per_class.melt(id_vars="Class", var_name="Metric", value_name="Score")
        fig = px.bar(pc_long, x="Class", y="Score", color="Metric", barmode="group",
                     color_discrete_sequence=["#2a78d6", "#eb6834", "#1baf7a"],
                     text_auto=".2f", labels={"Class": ""})
        fig.update_traces(marker_line_color="white", marker_line_width=2, textposition="outside",
                          hovertemplate="%{x} %{fullData.name}: %{y:.3f}<extra></extra>")
        fig.update_yaxes(range=[0, 1.08], showgrid=True, gridcolor="rgba(137,135,129,0.18)")
        fig.update_xaxes(showgrid=False)
        st.plotly_chart(style_fig(fig, 360))

        short = test_rows["is_short"].astype(bool)    
        st.warning(
        f"**Why Neutral scores poorly (F1 {per_class.loc[1, 'F1']:.2f}).** Ratings are U-shaped: "
        "most customers give 1 or 5 stars, so only ~10% of reviews are 3-star Neutral. "
        "A 3-star review's text usually reads as mildly positive or mildly negative "
        "(\"ok naman pero late\"), so the model confuses Neutral with both neighbours - "
        "visible in the middle row and column of the confusion matrix. This is a property "
        "of the labels, not a bug, and it is reported as-is.")
    st.caption(f"Short reviews (under 3 words) are kept: {(y[short] == p[short]).mean():.0%} accuracy "
               f"on {short.sum()} short reviews vs {(y[~short] == p[~short]).mean():.0%} on "
               f"{(~short).sum()} longer ones. Dropping them would remove mostly Positive reviews "
               "and skew the class balance.")
    
