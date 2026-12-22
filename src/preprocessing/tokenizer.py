import re
from typing import List, Set, Tuple

# Comprehensive recruitment-safe English stopword set
ENGLISH_STOPWORDS: Set[str] = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any", "are",
    "aren't", "as", "at", "be", "because", "been", "before", "being", "below", "between",
    "both", "but", "by", "can't", "cannot", "could", "couldn't", "did", "didn't", "do",
    "does", "doesn't", "doing", "don't", "down", "during", "each", "few", "for", "from",
    "further", "had", "hadn't", "has", "hasn't", "have", "haven't", "having", "he", "he'd",
    "he'll", "he's", "her", "here", "here's", "hers", "herself", "him", "himself", "his",
    "how", "how's", "i", "i'd", "i'll", "i'm", "i've", "if", "in", "into", "is", "isn't",
    "it", "it's", "its", "itself", "let's", "me", "more", "most", "mustn't", "my", "myself",
    "no", "nor", "not", "of", "off", "on", "once", "only", "or", "other", "ought", "our",
    "ours", "ourselves", "out", "over", "own", "same", "shan't", "she", "she'd", "she'll",
    "she's", "should", "shouldn't", "so", "some", "such", "than", "that", "that's", "the",
    "their", "theirs", "them", "themselves", "then", "there", "there's", "these", "they",
    "they'd", "they'll", "they're", "they've", "this", "those", "through", "to", "too",
    "under", "until", "up", "very", "was", "wasn't", "we", "we'd", "we'll", "we're", "we've",
    "were", "weren't", "what", "what's", "when", "when's", "where", "where's", "which",
    "while", "who", "who's", "whom", "why", "why's", "with", "won't", "would", "wouldn't",
    "you", "you'd", "you'll", "you're", "you've", "your", "yours", "yourself", "yourselves"
}

TOKEN_PATTERN = re.compile(
    r"c\+\+|c\#|\.net|ci/cd|pl/sql|t-sql|tcp/ip|ui/ux|a/b|\b[a-zA-Z0-9]+(?:[.\-][a-zA-Z0-9]+)*\b",
    re.IGNORECASE,
)


def tokenize_with_spans(text: str, remove_stopwords: bool = False, min_len: int = 1) -> List[Tuple[str, int, int]]:
    """
    Tokenizes text and preserves exact (start, end) character offsets in the input string.
    """
    if not text:
        return []

    results: List[Tuple[str, int, int]] = []
    for match in TOKEN_PATTERN.finditer(text):
        tok = match.group(0).lower().strip(".")
        if len(tok) < min_len:
            continue
        if remove_stopwords and tok in ENGLISH_STOPWORDS:
            continue
        # Adjust span if trailing dots were stripped
        raw = match.group(0)
        left_trim = len(raw) - len(raw.lstrip("."))
        right_trim = len(raw) - len(raw.rstrip("."))
        start = match.start() + left_trim if tok != ".net" else match.start()
        end = match.end() - right_trim if right_trim > 0 else match.end()
        if tok == ".net":
            tok_final = ".net"
            start, end = match.start(), match.end()
        else:
            tok_final = tok
        results.append((tok_final, start, end))
    return results


def tokenize(text: str, remove_stopwords: bool = False, min_len: int = 1) -> List[str]:
    """
    Splits text into tokens using regex, capturing technical terms like 'c++', 'c#', '.net', 'node.js', 'ci/cd'.
    """
    return [tok for tok, _, _ in tokenize_with_spans(text, remove_stopwords=remove_stopwords, min_len=min_len)]


def ngrams(tokens: List[str], n: int) -> List[str]:
    """
    Generates n-grams for phrase matching.
    """
    if not tokens or n < 1 or len(tokens) < n:
        return []
    return [" ".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


def preprocess_pipeline(text: str, remove_stopwords: bool = True, apply_stemming: bool = True) -> List[str]:
    """
    Academic NLP Preprocessing Pipeline from Scratch:
    Raw Text -> Boundary-Safe Tokenization -> Stopword Removal -> Custom Porter Stemming
    """
    tokens = tokenize(text, remove_stopwords=remove_stopwords)
    if apply_stemming:
        from ..nlp.stemmer import stem_tokens
        tokens = stem_tokens(tokens)
    return tokens
