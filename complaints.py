"""ReviewLens - complaints.py: rebuild the complaint + branch files from ALL reviews.

Same rules as Part 7 of midterm_demonstration_.py. Called by pipeline.py after each upload.
"""
import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

from config import (BRANCH_PRIORITIES_CSV, BRANCH_SUMMARY_CSV, NOTABLE_LIFT,
                    TERMS_BRANCH_CSV, TERMS_CHAIN_CSV, THEMES_BRANCH_CSV)
from text_utils import NEGATIONS, _REPEAT_RE, normalize, tokenize

MIN_THEME_HITS = 3

GENERIC = {"order", "orders", "ordered", "ordering", "food", "foods", "jollibee", "jolibee",
           "jollibe", "jabee", "delivery", "deliver", "delivered", "foodpanda", "panda", "branch",
           "store", "restaurant", "meal", "meals", "item", "items", "time", "times", "got", "get",
           "just", "like", "really", "please", "pls", "plss", "sana", "ok", "okay", "ung", "nyo",
           "niyo", "po", "nag", "did", "does", "super", "sobrang", "ave"} | NEGATIONS


def is_useful_term(term, branch_words):
    """Hide terms made only of generic words, emoji/numbers, or ending on a negation."""
    w = term.split()
    if not any(c.isalpha() for c in term) or (len(w) > 1 and w[-1] in NEGATIONS):
        return False
    return not all(x in GENERIC or x in branch_words for x in w)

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


def _write(df, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")


def rebuild_all(master):
    """Rebuild the 5 summary files the dashboard reads, from every review in `master`."""
    # branch summary: all reviews
    summary = (master.groupby("Branch")
               .agg(n_reviews=("sentiment", "size"),
                    n_negative=("sentiment", lambda v: (v == "Negative").sum()))
               .reset_index())
    summary["pct_negative"] = summary["n_negative"] / summary["n_reviews"]
    summary["usable"] = summary["Branch"].map(master.groupby("Branch")["branch_usable"].first()).fillna(False)
    _write(summary, BRANCH_SUMMARY_CSV)

    # complaint corpus: negative, not the rider's fault, branches with enough reviews
    complaints = master[(master["sentiment"] == "Negative")
                        & ~master["rider_blamed"].astype(bool)
                        & master["branch_usable"].astype(bool)].copy()
    complaints["text_clean"] = complaints["text_clean"].fillna("").astype(str)
    if complaints.empty:
        return

    # chain terms
    counter = CountVectorizer(preprocessor=normalize, tokenizer=tokenize, token_pattern=None,
                              lowercase=False, ngram_range=(1, 3), min_df=3)
    X = counter.fit_transform(complaints["text_clean"])
    terms = pd.DataFrame({"term": counter.get_feature_names_out(),
                          "reviews": (X > 0).sum(0).A1, "count": X.sum(0).A1})
    branch_words = {w for b in complaints["Branch"].unique() for w in tokenize(normalize(b))}
    terms = terms[terms["term"].map(lambda t: is_useful_term(t, branch_words))]
    terms = terms.sort_values(["reviews", "count"], ascending=False).head(50)
    terms_chain = terms.assign(n_reviews=terms["reviews"],
                               pct_reviews=terms["reviews"] / len(complaints))
    _write(terms_chain[["term", "n_reviews", "pct_reviews"]], TERMS_CHAIN_CSV)

    # branch terms
    rows = []
    for branch, grp in complaints.groupby("Branch"):
        bc = CountVectorizer(preprocessor=normalize, tokenizer=tokenize, token_pattern=None,
                             lowercase=False, ngram_range=(1, 3), min_df=1)
        try:
            m = bc.fit_transform(grp["text_clean"])
        except ValueError:          # branch has no usable words
            continue
        bt = pd.DataFrame({"term": bc.get_feature_names_out(), "n_reviews": (m > 0).sum(0).A1})
        rows.append(bt.sort_values("n_reviews", ascending=False).head(50).assign(Branch=branch))
    _write(pd.concat(rows, ignore_index=True) if rows
           else pd.DataFrame(columns=["term", "n_reviews", "Branch"]), TERMS_BRANCH_CSV)

    # themes
    theme_text = complaints["text_clean"].map(lambda t: _REPEAT_RE.sub(r"\1", t.lower()))
    for theme, terms_text in THEMES.items():
        patterns = [term_to_regex(t) for t in split_terms(terms_text)] + EXTRA_REGEX.get(theme, [])
        rx = re.compile("|".join(patterns))
        complaints[theme] = theme_text.map(lambda t, rx=rx: bool(rx.search(t)))
    names = list(THEMES)
    chain_rate = complaints[names].mean()
    hits = complaints.groupby("Branch")[names].sum()
    size = complaints.groupby("Branch").size()
    lift = hits.div(size, axis=0).div(chain_rate, axis=1)

    theme_rows = [{"Branch": b, "theme_label": t, "chain_rate": chain_rate[t],
                   "rate": hits.loc[b, t] / size[b], "lift": lift.loc[b, t],
                   "n_hits": hits.loc[b, t], "n_complaints": size[b],
                   "notable": bool(lift.loc[b, t] > NOTABLE_LIFT and hits.loc[b, t] >= MIN_THEME_HITS)}
                  for b in size.index for t in names]
    _write(pd.DataFrame(theme_rows), THEMES_BRANCH_CSV)

    # priorities
    pri = []
    for b in lift.index:
        el = lift.loc[b][hits.loc[b] >= MIN_THEME_HITS].sort_values(ascending=False)
        t1 = el.index[0] if len(el) else None
        t2 = el.index[1] if len(el) > 1 else None
        pri.append({"Branch": b, "n_complaints": int(size[b]),
                    "top_issue_1": t1, "top_issue_1_lift": el.iloc[0] if t1 else np.nan,
                    "top_issue_1_rate": hits.loc[b, t1] / size[b] if t1 else 0,
                    "top_issue_2": t2, "top_issue_2_lift": el.iloc[1] if t2 else np.nan,
                    "top_issue_2_rate": hits.loc[b, t2] / size[b] if t2 else 0,
                    "share_of_chain_complaints": size[b] / size.sum()})
    _write(pd.DataFrame(pri), BRANCH_PRIORITIES_CSV)


_THEME_RX = {}


def theme_rates(df):
    """Share of complaints in `df` (rows of predictions.csv) that mention each theme.

    Returns (Series theme -> share, number of complaints). Used by the Compare tab.
    """
    if not _THEME_RX:
        for theme, terms_text in THEMES.items():
            patterns = [term_to_regex(t) for t in split_terms(terms_text)] + EXTRA_REGEX.get(theme, [])
            _THEME_RX[theme] = re.compile("|".join(patterns))
    c = df[(df["sentiment"] == "Negative") & ~df["rider_blamed"].astype(bool)
           & df["branch_usable"].astype(bool)]
    text = c["text_clean"].fillna("").astype(str).map(lambda t: _REPEAT_RE.sub(r"\1", t.lower()))
    rates = {theme: (text.map(lambda t, rx=rx: bool(rx.search(t))).mean() if len(c) else np.nan)
             for theme, rx in _THEME_RX.items()}
    return pd.Series(rates), len(c)