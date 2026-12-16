"""Words and phrases that set each cluster apart from the others.

Each cluster's tickets are joined into one document and scored with TF-IDF
across clusters, so words every cluster uses ("error", "please") score low
and words specific to one issue ("webhook timeout") score high. This labels a
cluster without an API key.
"""
import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

# Words that show up in support tickets about anything.
TICKET_WORDS = {
    "issue", "issues", "problem", "problems", "help", "please", "urgent", "critical",
    "getting", "get", "got", "keep", "keeps", "still", "just", "today", "anyone",
    "hi", "hello", "thanks", "team", "seeing", "happening", "know", "need", "work",
    "working", "doesn", "don", "isn", "won", "can", "ve", "ll", "re", "asap",
    "again", "really", "since", "every", "time", "times", "constantly", "priority",
}
STOP_WORDS = ENGLISH_STOP_WORDS | TICKET_WORDS
TOKEN_RE = re.compile(r"[a-z][a-z0-9_.-]*[a-z0-9]")
CLAUSE_RE = re.compile(r"[,;:!?()]|\.(?=\s|$)")


def terms_of(text):
    """Words and two-word phrases, where a phrase is two words that are next
    to each other in the ticket. Dropping stop words first would turn
    "failing for our primary tenant" into the phrase "failing primary"."""
    words, pairs = [], []
    for part in CLAUSE_RE.split(text.lower()):  # no phrases across "tenant. Employees"
        tokens = TOKEN_RE.findall(part)
        words += [t for t in tokens if t not in STOP_WORDS]
        pairs += [f"{a} {b}" for a, b in zip(tokens, tokens[1:])
                  if a not in STOP_WORDS and b not in STOP_WORDS]
    return words + pairs


def cluster_keywords(texts_by_cluster, top_n=3):
    """{cluster_id: [texts]} -> {cluster_id: [up to top_n keywords]}"""
    ids = [cid for cid, texts in texts_by_cluster.items() if texts]
    if not ids:
        return {}
    docs = [" ".join(texts_by_cluster[cid]) for cid in ids]
    vectorizer = TfidfVectorizer(analyzer=terms_of, sublinear_tf=True)
    try:
        matrix = vectorizer.fit_transform(docs)
    except ValueError:  # nothing left after stop words
        return {cid: [] for cid in ids}
    terms = vectorizer.get_feature_names_out()

    # A phrase says more than either of its words ("webhook timeouts").
    boost = [PHRASE_BOOST if " " in t else 1.0 for t in terms]

    out = {}
    for row, cid in enumerate(ids):
        scores = matrix[row].toarray().ravel() * boost
        picked, used = [], set()
        for i in scores.argsort()[::-1]:
            if scores[i] <= 0 or len(picked) == top_n:
                break
            term = terms[i]
            stems = {_stem(w) for w in term.split()}
            # skip "timeout" after "webhook timeouts", and the reverse
            if stems & used:
                continue
            picked.append(term)
            used |= stems
        out[cid] = picked
    return out


PHRASE_BOOST = 1.5


def _stem(word):
    return word[:-1] if word.endswith("s") and len(word) > 3 else word


def describe(keywords):
    """"Tickets about webhook timeouts, v0.14 and retries" """
    if not keywords:
        return ""
    words = list(keywords)
    listed = words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]
    return f"Tickets about {listed}"
