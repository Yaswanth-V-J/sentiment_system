"""
preprocessing.py - Advanced NLP Preprocessing Pipeline
Student Feedback Sentiment Analysis System
"""

import re
import emoji
from textblob import TextBlob

# ─── Slang Dictionary ────────────────────────────────────────────────────────
SLANG_MAP = {
    "gr8": "great", "idk": "i do not know", "lol": "laughing",
    "btw": "by the way", "omg": "oh my god", "tbh": "to be honest",
    "imo": "in my opinion", "ngl": "not going to lie", "rn": "right now",
    "atm": "at the moment", "brb": "be right back", "gg": "good game",
    "afk": "away from keyboard", "fyi": "for your information",
    "smh": "shaking my head", "imo": "in my opinion", "nvm": "never mind",
    "bc": "because", "w/": "with", "w/o": "without", "thx": "thanks",
    "ty": "thank you", "np": "no problem", "plz": "please", "pls": "please",
    "ur": "your", "u": "you", "r": "are", "2": "to", "4": "for",
    "b4": "before", "luv": "love", "hv": "have", "wud": "would",
    "cud": "could", "shud": "should", "gonna": "going to",
    "wanna": "want to", "gotta": "got to", "kinda": "kind of",
    "sorta": "sort of", "dunno": "do not know", "lemme": "let me",
    "gimme": "give me", "hafta": "have to", "tryna": "trying to",
    "prolly": "probably", "def": "definitely", "tho": "though",
    "thru": "through", "coz": "because", "cos": "because",
}

# ─── Emoji Sentiment Lists ────────────────────────────────────────────────────
POSITIVE_EMOJIS = {"😊","😀","😄","😁","🥰","😍","🤩","😎","👍","❤️",
                   "💯","✨","🌟","⭐","🎉","🎊","👏","🙌","💪","🔥",
                   "😃","😆","😂","🤗","😇","🥳","💖","💝","🌈","👌"}

NEGATIVE_EMOJIS = {"😡","😠","😤","😒","😞","😟","😣","😖","😩","😫",
                   "👎","💔","😢","😭","😰","😨","🤬","😾","💢","⚡",
                   "😑","😐","🙄","😬","😪","🥱","😴","💀","☠️","🤮"}


def handle_emojis(text: str):
    """Convert emojis to text descriptions and count sentiment emojis."""
    pos_count = sum(1 for ch in text if ch in POSITIVE_EMOJIS)
    neg_count = sum(1 for ch in text if ch in NEGATIVE_EMOJIS)
    text = emoji.demojize(text, delimiters=(" ", " "))
    return text, pos_count, neg_count


def replace_slang(text: str) -> str:
    """Replace slang terms with their full forms."""
    words = text.split()
    return " ".join(SLANG_MAP.get(w.lower(), w) for w in words)


def handle_negations(text: str) -> str:
    """Join negation words with the following word: not good → not_good."""
    negations = r"\b(not|no|never|neither|nor|barely|hardly|scarcely|seldom)\b\s+(\w+)"
    return re.sub(negations, lambda m: m.group(1) + "_" + m.group(2), text, flags=re.IGNORECASE)


def spell_correct(text: str) -> str:
    """Apply TextBlob spell correction."""
    try:
        return str(TextBlob(text).correct())
    except Exception:
        return text


def clean_text(text: str) -> str:
    """Lowercase and remove unwanted symbols, keeping ! and ? for sentiment."""
    text = text.lower()
    # Keep alphanumeric, spaces, !, ?, apostrophes, underscores (from negation)
    text = re.sub(r"[^a-z0-9\s!?'_]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def preprocess(text: str, spell_check: bool = False):
    """
    Full preprocessing pipeline.
    Returns: (processed_text, polarity_score, pos_emoji_count, neg_emoji_count)
    """
    if not isinstance(text, str) or not text.strip():
        return "", 0.0, 0, 0

    # 1. Emoji handling
    text, pos_emojis, neg_emojis = handle_emojis(text)

    # 2. Slang replacement
    text = replace_slang(text)

    # 3. Spell correction (optional — slow on large datasets)
    if spell_check:
        text = spell_correct(text)

    # 4. Negation handling
    text = handle_negations(text)

    # 5. Clean text
    text = clean_text(text)

    # 6. Polarity score via TextBlob
    try:
        polarity = TextBlob(text.replace("_", " ")).sentiment.polarity
    except Exception:
        polarity = 0.0

    return text, polarity, pos_emojis, neg_emojis
