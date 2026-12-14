"""Step 7: plain words for managers. Usage:  python step7_patch.py dashboard\\app.py
Makes a backup first (app_before_step7.py) and changes nothing if any line is not found."""
import shutil
import sys
from pathlib import Path

p = Path(sys.argv[1] if len(sys.argv) > 1 else "dashboard/app.py")
s = p.read_text(encoding="utf-8")

R=[
('tabs = st.tabs(["Sentiment Overview", "Complaint Summary", "Branch Comparison",\n                "Review Table", "Evaluation", "Compare"])',
 'tabs = st.tabs(["Overview", "Complaints", "Branches", "All reviews", "Before vs after"]\n               + (["Model check (developers)"] if show_dev else []))'),
('    for kind, text in st.session_state.pop("upload_msgs", []):\n        getattr(st, kind)(text)\n',
 '    for kind, text in st.session_state.pop("upload_msgs", []):\n        getattr(st, kind)(text)\n    show_dev = st.checkbox("Show developer tab (model check)", value=False)\n'),
('k2.metric("Negative reviews", f"{len(neg) / len(view):.1%}")','k2.metric("Share of negative reviews", f"{len(neg) / len(view):.1%}",\n                  help="Negative = 1 or 2 stars.")'),
('''f"\\"Times the chain average\\" compares how often an issue comes up at this branch "''','''f"\\"Vs. average branch\\" compares how often an issue comes up at this branch "'''),
('"top_issue_1_lift": st.column_config.NumberColumn("Times the chain average", format="%.1f×")','"top_issue_1_lift": st.column_config.NumberColumn("Vs. average branch", format="%.1f×",\n                                                              help="2.0× = this issue shows up twice as often here as at the average branch.")'),
('"top_issue_1_rate": st.column_config.NumberColumn("% of branch complaints", format="%.0f%%")','"top_issue_1_rate": st.column_config.NumberColumn("Share of this branch\'s complaints", format="%.0f%%")'),
('"top_issue_2_lift": st.column_config.NumberColumn("Second issue vs chain", format="%.1f×")','"top_issue_2_lift": st.column_config.NumberColumn("Second issue vs. average branch", format="%.1f×")'),
('st.column_config.NumberColumn("Share of all complaints",','st.column_config.NumberColumn("Share of all branches\' complaints",'),
('"rate": st.column_config.NumberColumn("% of branch complaints", format="%.0f%%")','"rate": st.column_config.NumberColumn("Share of this branch\'s complaints", format="%.0f%%")'),
('"lift": st.column_config.NumberColumn("Times the chain average", format="%.1f×")','"lift": st.column_config.NumberColumn("Vs. average branch", format="%.1f×",\n                                                    help="2.0× = twice as often as at the average branch.")'),
('Orange cells come up more than {NOTABLE_LIFT}× as often as the chain average ','Orange cells come up more than {NOTABLE_LIFT}× as often as at the average branch '),
('{customdata[0]:.1f}× the chain average<extra>','{customdata[0]:.1f}× the average branch<extra>'),
('st.caption(f"All reviews, not just the test sample. The line marks the chain average "','st.caption(f"All reviews. The line marks the average of all branches "'),
('annotation_text=f"Chain average {chain_neg:.0%}"','annotation_text=f"All-branch average {chain_neg:.0%}"'),
('''"Sentiment", help="From the customer's star rating"''','''"From stars", help="Negative = 1-2 stars, Neutral = 3, Positive = 4-5"'''),
('"Predicted", help="What ReviewLens read from the review text"','"From the text", help="What ReviewLens understood from the words of the review"'),
('k1.metric("Negative reviews", f"{neg_a:.1%}",','k1.metric("Share of negative reviews", f"{neg_a:.1%}",'),
('("Negative reviews", f"{(view[SENTIMENT_COL]','("Share of negative reviews", f"{(view[SENTIMENT_COL]'),
]
def must_find_once(text, label):
    if s.count(text) != 1:
        sys.exit(f"STOPPED, nothing changed. Could not find exactly 1 copy of: {label!r}\n"
                 f"(found {s.count(text)}). Fix that spot by hand or send it to me.")


for a, b in R:
    must_find_once(a, a[:70])
    s = s.replace(a, b)
anchor='tabs = st.tabs(["Overview"'
box='''with st.expander("How to read this dashboard"):
    st.markdown(
        "- **Negative / Neutral / Positive** come from the customer's stars: 1-2 = negative, 3 = neutral, 4-5 = positive.\\n"
        "- **Complaint** = a negative review that is about the branch, not the delivery rider, at a branch with at least 30 reviews.\\n"
        "- **Vs. average branch** (for example 2.0×) = how much more often an issue shows up here than at the average Jollibee branch. "
        f"Above {NOTABLE_LIFT}× is worth a look.\\n"
        "- **pts** = percentage points. Going from 49% to 45% is -4 pts.\\n"
        "- **Before vs after** compares two periods, for example before and after you add new reviews.")

'''
s=s.replace(anchor,box+anchor,1)
h5="# ------------------------------------------------------------------ 5. evaluation\n"
h6="# ------------------------------------------------------------------ 6. compare\n"
must_find_once(h5, h5.strip()); must_find_once(h6, h6.strip())
i,j=s.index(h5),s.index(h6)
ev=s[i:j]; s=s[:i]+s[j:]
ev=ev.replace("with tabs[4]:","with tabs[5]:",1)
must_find_once('with tabs[5]:\n    st.subheader("Compare two periods")', "Compare tab header")
s=s.replace('with tabs[5]:\n    st.subheader("Compare two periods")','with tabs[4]:\n    st.subheader("Compare two periods")',1)
s=s.rstrip("\n")+"\n\n# ------------------------------------------------------------------ developer tab (last on purpose,\n# so its tables are not in the manager's export)\nif not show_dev:\n    st.stop()\n"+ev
shutil.copy2(p, p.with_name("app_before_step7.py"))
p.write_text(s, encoding="utf-8")
print("Done. Backup saved as app_before_step7.py")