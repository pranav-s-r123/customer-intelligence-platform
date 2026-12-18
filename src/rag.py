from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

PLAYBOOK = Path(__file__).resolve().parent.parent / "docs" / "retention_playbook.md"

SEGMENT_TAGS = {
    "Champions": "segment_champions",
    "At-risk (slipping)": "segment_atrisk",
    "Recent regulars": "segment_regulars",
    "Lost one-time buyers": "segment_lost",
}


# ---------- Step 1: split the playbook into chunks (one chunk per ## section) ----------
def load_chunks():
    chunks = []
    for block in PLAYBOOK.read_text().split("## ")[1:]:
        title, body = block.split("\n", 1)
        title = title.strip()
        chunks.append({"title": title, "text": title + "\n" + body.strip()})
    return chunks


# ---------- Step 2: turn every chunk into a TF-IDF vector (built once at start-up) ----------
CHUNKS = load_chunks()
VECTORIZER = TfidfVectorizer()
MATRIX = VECTORIZER.fit_transform([c["text"] for c in CHUNKS])


# ---------- Step 3: retrieve the chunks that match the customer ----------
def retrieve(query, k=3):
    scores = cosine_similarity(VECTORIZER.transform([query]), MATRIX)[0]
    wanted = set(query.split())
    for i, chunk in enumerate(CHUNKS):
        segments = [w for w in chunk["text"].split() if w.startswith("segment_")]
        if segments and not wanted.intersection(segments):
            scores[i] = 0          # metadata filter: skip chunks written for other segments
    best = scores.argsort()[::-1][:k]
    return [
        {"title": CHUNKS[i]["title"], "text": CHUNKS[i]["text"], "score": float(scores[i])}
        for i in best
        if scores[i] > 0
    ]


def build_query(profile):
    tags = [f"risk_{profile['churn_risk']}", SEGMENT_TAGS.get(profile["segment"], "")]
    if profile["predicted_clv"] >= 500:      # change this limit to fit your data
        tags.append("value_high")
    return " ".join(t for t in tags if t)



# ---------- Step 4: write the recommendation from the retrieved text ----------
def why_text(profile):
    f = profile.get("features", {})
    return (
        f"This customer is in the {profile['segment']} segment, with {profile['churn_risk']} churn risk "
        f"({profile['churn_probability']:.0%}). Their last order was {f.get('recency', 0):.0f} days ago, "
        f"they have placed {f.get('frequency', 0):.0f} orders, and their predicted spend over "
        f"the next 90 days is GBP {profile['predicted_clv']:.2f}."
    )


def actions_from(hits):
    actions = []
    for h in hits[:2]:
        actions += [line[2:].strip() for line in h["text"].splitlines() if line.startswith("- ")]
    return actions[:4]


def explain(profile):
    hits = retrieve(build_query(profile))
    return {"why": why_text(profile), "actions": actions_from(hits),
            "sources": [h["title"] for h in hits[:2]]}