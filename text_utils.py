import re
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


# Bisaya-only words (alphabetical): a review containing one is out of scope
# (English/Tagalog/Taglish only). Words shared with Tagalog are left out.
BISAYA_MARKERS = [
    "bitaw", "bugnaw", "daghan", "didto", "dili", "diri", "dugay", "gamay",
    "ganahan", "gyud", "imong", "jud", "kaau", "kaayo", "kaayong", "kaayu",
    "karon", "kuwang", "lami", "lamia", "naa", "ngano", "nganong", "nimo",
    "nindot", "pud", "unsa", "unya", "walay",
]


def to_sentiment(s):
    """Target variable: 1-2 stars Negative, 3 Neutral, 4-5 Positive."""
    if pd.isna(s):
        return None
    return "Negative" if s <= 2 else "Neutral" if s == 3 else "Positive"


def clean_text(s):
    """Remove invisible Unicode characters and extra spaces (keeps case and emoji)."""
    if pd.isna(s):
        return ""
    s = re.sub(r"[\u200b\u200c\u200d\u200e\u200f\u2060\ufeff\u00ad]", "", str(s))
    return re.sub(r"\s+", " ", s).strip()


# Finds web links.
_URL_RE = re.compile(r"https?://\S+|www\.\S+")

# Finds a character repeated 3+ times in a row.  (.) grabs any one character,
# \1 means "that same character again", {2,} means "2 or more more times".
#   "soooo good" -> finds "oooo"
_REPEAT_RE = re.compile(r"(.)\1{2,}")


def normalize(text):
    text = str(text).lower()
    text = _URL_RE.sub(" ", text)              # replace links with a space
    return _REPEAT_RE.sub(r"\1\1", text)       # keep only 2 copies: "soooo" -> "soo"



# Negation words are never removed: "not good", "hindi masarap" flip the meaning.
NEGATIONS = frozenset({
    # English
    "arent", "cannot", "cant", "didnt", "doesnt", "dont", "isnt", "neither",
    "never", "no", "nobody", "none", "nor", "not", "nothing", "nowhere",
    "wasnt", "werent", "without", "wont",
    # Tagalog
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

_APOS_RE = re.compile(r"['’`]")

# Invisible emoji add-ons (skin-tone colours, joiners).
_EMOJI_MODIFIERS_RE = re.compile(r"[\U0001F3FB-\U0001F3FF\ufe0e\ufe0f\u200d]")

# Unicode ranges where emoji live.
_EMOJI = (
    r"\U0001F300-\U0001F5FF\U0001F600-\U0001F64F\U0001F680-\U0001F6FF"
    r"\U0001F900-\U0001F9FF\U0001FA70-\U0001FAFF\u2600-\u27bf\u2b50\u2b55"
)

# One token = a word or a single emoji.
_TOKEN_RE = re.compile(rf"[a-z0-9ñ]+|[{_EMOJI}]")


def tokenize(text):
    """Split into words and emoji, drop stopwords (but keep negations). No stemming."""
    text = _APOS_RE.sub("", text)
    text = _EMOJI_MODIFIERS_RE.sub("", text)
    return [t for t in _TOKEN_RE.findall(text) if t not in STOPWORDS]