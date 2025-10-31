import re, math
from urllib.parse import urlsplit, urlunsplit


def tokenize(text):
    tokenizer = re.compile(r'\w+|[^\s\w]+')
    return tokenizer.findall(text.lower())


STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "he", "in", "is", "it", "its", "of", "on", "or", "that", "the", "to",
    "was", "were", "will", "with", "this", "these", "those", "you", "your",
    "we", "they", "their", "there", "which", "about", "can", "may", "also",
    "into", "than", "other", "such", "more", "most", "any", "all", "who",
    "should", "not", "while", "when", "because", "before", "after"
}

VERB_LIKE = {
    "use", "uses", "used", "using", "take", "takes", "taken", "taking",
    "treat", "treats", "treated", "treating", "cause", "causes", "caused",
    "causing", "include", "includes", "included", "including", "occur",
    "occurs", "occurred", "occurring", "provide", "provides", "provided",
    "providing"
}
    
def choose_best_entry(entries):
    """Use common sense to pick one MedlinePlus entry: prefer medication monographs."""
    def href(e):
        links = e.get("link") or []
        return links[0].get("href") if links else ""
    # Prefer canonical medication pages
    for e in entries:
        if "/druginfo/meds/" in href(e):
            return e
    # otherwise, just take the first
    return entries[0]

def strip_query(url: str) -> str:
    """Drop tracking/query params from the URL."""
    parts = urlsplit(url)
    return urlunsplit((parts.scheme, parts.netloc, parts.path, "", ""))

def only_has_letters(token: str) -> bool:
    """Exclude tokens consisting only of symbols, numbers, or punctuation."""
    return any(ch.isalpha() for ch in token)


def is_meaningful(token: str) -> bool:
    """Decide whether a token should be included in TF-IDF analysis."""
    if not only_has_letters(token):
        return False
    if len(token) <= 2:
        return False
    if token in STOPWORDS or token in VERB_LIKE:
        return False
    # Filter out obvious verb/adverb suffixes when possible (cheap noun proxy).
    if token.endswith("ly") or token.endswith("ing") or token.endswith("ed"):
        return False
    return True
    
def tfidf_top_terms(token_lists, top_n=5):
    """Compute TF-IDF across all docs and return the top tokens per doc."""
    N = len(token_lists)
    # document frequency
    df = {}
    for toks in token_lists:
        seen = set(t for t in toks if is_meaningful(t))
        for t in seen:
            df[t] = df.get(t, 0) + 1

    results = []
    for toks in token_lists:
        tf = {}
        for t in toks:
            if is_meaningful(t):
                tf[t] = tf.get(t, 0) + 1
        tfidf = {}
        for t, freq in tf.items():
            # Fall back to pure term frequency when N == 1 so single-doc
            # lookups still return useful keywords.
            if N <= 1 or df[t] == 0:
                tfidf[t] = freq
            else:
                tfidf[t] = freq * math.log(N / df[t])
        top_terms = sorted(tfidf.items(), key=lambda kv: kv[1], reverse=True)[:top_n]
        results.append([t for t, _ in top_terms])
    return results
