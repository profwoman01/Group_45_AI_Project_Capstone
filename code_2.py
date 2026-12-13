import re
from typing import Any
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

PIDGIN_EXPANSIONS = {
    r"\bfit\b": "can eligible",
    r"\bdey\b": "is am are at",
    r"\bna\b": "is",
    r"\bwetin\b": "what",
    r"\bwey\b": "which that who",
    r"\bdem\b": "they them",
    r"\bcomot\b": "come out published released",
    r"\bpaper(s)?\b": "document documents form receipt",
    r"\bcarry\b": "bring upload attach",
    r"\bwahala\b": "issue problem error",
    r"\bsmall-small\b": "installment installments",
    r"\bcollect\b": "receive get",
    r"\babi\b": "or",
}


def normalize_query(query: str) -> str:
    text = query.lower()
    for pattern, expansion in PIDGIN_EXPANSIONS.items():
        text = re.sub(pattern, f" {expansion} ", text)
    return re.sub(r"\s+", " ", text).strip()


class CampusDeskRetriever:
    """Retrieves top-3 passages across all notices using predicted intent as a priority boost."""

    def __init__(self, corpus_records: list[dict[str, Any]], intent_boost: float = 0.22):
        self.corpus_df = pd.DataFrame(corpus_records)
        self.lookup = {rec["passage_id"]: rec for rec in corpus_records}
        self.intent_boost = intent_boost
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), lowercase=True)
        self.matrix = self.vectorizer.fit_transform(self.corpus_df["text"].tolist())

    def retrieve(self, query: str, predicted_intent: str, top_k: int = 3):
        norm_q = normalize_query(query)
        q_vec = self.vectorizer.transform([norm_q])
        sims = cosine_similarity(q_vec, self.matrix).flatten()

        boosted = np.array([
            score + (self.intent_boost if hint == predicted_intent else 0.0)
            for score, hint in zip(sims, self.corpus_df["intent_hint"])
        ])

        top_indices = np.argsort(-boosted)[:top_k]
        top_passages = []
        for idx in top_indices:
            item = self.corpus_df.iloc[idx].to_dict()
            item["similarity_score"] = round(float(sims[idx]), 4)
            item["intent_boosted_score"] = round(float(boosted[idx]), 4)
            top_passages.append(item)

        linked_amendments = []
        seen_ids = {p["passage_id"] for p in top_passages}
        for p in top_passages:
            for amb_id in p.get("amended_by", []):
                if amb_id in self.lookup and amb_id not in seen_ids:
                    linked_amendments.append(self.lookup[amb_id])
                    seen_ids.add(amb_id)

        return top_passages, linked_amendments


def build_grounded_prompt(
    query: str,
    predicted_intent: str,
    reply_language: str,
    evidence_passages: list[dict[str, Any]],
) -> str:
    """Builds a strict grounding prompt for a local or Hugging Face seq2seq/causal generator."""
    evidence_block = "\n".join(
        f"[{p['passage_id']}] (Date: {p['date']}, Doc: {p['doc_id']}, Amends: {p.get('amends') or 'None'}) "
        f"{p['text']}"
        for p in evidence_passages
    )
    lang_label = "Nigerian Pidgin" if reply_language == "pcm" else "English"
    return f"""You are CampusDesk AI for Lagoon Valley University of Technology (LVUT).
Answer ONLY using the provided evidence passages.
Rules:
1. Cite exact [PASSAGE-ID] tags on every material claim.
2. When a newer amendment notice changes a rule, apply the amendment ONLY to the specific rule/faculty/date it alters, and keep unchanged rules intact.
3. If the evidence only partially answers the question or omits a topic (such as late appeals), answer what is supported and explicitly state what is missing in the notices. Never guess.
4. Write the response in {lang_label}.

Predicted Intent: {predicted_intent}
Student Question: {query}

Evidence Passages:
{evidence_block}
"""


def generate_with_hf_model(prompt: str, generator_pipeline=None, max_new_tokens: int = 260) -> str:
    """Calls a small instruction/seq2seq Hugging Face pipeline (e.g., flan-t5-base or Qwen2.5-0.5B-Instruct)."""
    if generator_pipeline is None:
        raise ValueError("Pass a loaded transformers pipeline or use deterministic rule synthesis.")
    out = generator_pipeline(prompt, max_new_tokens=max_new_tokens, do_sample=False)
    if isinstance(out, list) and "generated_text" in out[0]:
        return out[0]["generated_text"].strip()
    return str(out)


# --- Sample LVUT Corpus for Testing ---
sample_corpus = [
    {
        "passage_id": "FEE-2026-01-P1",
        "doc_id": "REG-FEE-2026-01",
        "date": "2026-01-15",
        "intent_hint": "tuition_installment",
        "amends": None,
        "amended_by": ["FEE-2026-02-P1"],
        "text": "Undergraduate students may pay tuition in two installments: 60% before course registration opens and 40% before mid-semester examinations. Late payment attracts a NGN 10,000 penalty.",
    },
    {
        "passage_id": "FEE-2026-02-P1",
        "doc_id": "REG-FEE-2026-02",
        "date": "2026-02-02",
        "intent_hint": "tuition_installment",
        "amends": "FEE-2026-01-P1",
        "amended_by": [],
        "text": "Amendment: Final-year students in Engineering may pay the second 40% installment up to two weeks before final examinations with departmental clearance. All other rules in REG-FEE-2026-01 remain unchanged.",
    },
    {
        "passage_id": "DOC-2026-01-P2",
        "doc_id": "ADM-DOC-2026-01",
        "date": "2026-01-20",
        "intent_hint": "document_upload",
        "amends": None,
        "amended_by": [],
        "text": "Students must upload stamped fee receipts and admission letters in PDF format on the student portal to collect semester clearance slips.",
    },
]

retriever = CampusDeskRetriever(sample_corpus)
test_query = "How I fit pay school fees small-small and carry paper comot clearance?"
top_passages, linked_amendments = retriever.retrieve(
    query=test_query,
    predicted_intent="tuition_installment",
    top_k=3,
)

all_evidence = top_passages + linked_amendments
prompt = build_grounded_prompt(
    query=test_query,
    predicted_intent="tuition_installment",
    reply_language="en",
    evidence_passages=all_evidence,
)

print("Normalized query:", normalize_query(test_query))
print("\nTop passages:")
for p in top_passages:
    print(f"  - {p['passage_id']} (sim={p['similarity_score']}, boosted={p['intent_boosted_score']})")
print("\nLinked amendments:", [a["passage_id"] for a in linked_amendments])
print("\n--- GROUNDED PROMPT ---\n")
print(prompt)