# Project Capstone Group 45 
# CampusDesk AI — LVUT Bursary Helpdesk

CampusDesk AI is a bilingual (**English** and **Nigerian Pidgin**) student helpdesk assistant built for a fictional institution, **Lagoon Valley University of Technology (LVUT)**, covering its **2026/2027 Undergraduate Bursary Grant** workflow.

## What the Project Does
* **Understands Bilingual Requests:** Classifies typed or voice questions in English and Nigerian Pidgin into four intents (`deadlines`, `eligibility`, `required_documents`, and `fees`).
* **Retrieves Grounded Evidence:** Searches across eight approved bursary notices (7 PDF notices and 1 CSV fee/grant schedule) using stable passage IDs (`DOC-001-P1` to `DOC-008-ROW-06`).
* **Applies Scoped Amendments & Flags Gaps:** Enforces dated rule updates (such as moving the application deadline to **5 June 2026** and lowering the STEM CGPA cutoff to **2.75**) without altering unrelated rules, cites every material claim, provides supported next steps, and states clearly when information is missing from the notices.
* **Supports Safe Voice & Text Input:** Lets students choose their reply language (`en` or `pcm`), review/edit voice transcripts before submitting, fall back to typed text if transcription fails, and protects privacy by using fictional records and deleting temporary audio after transcription.

## How the System Works
```text
Student Input (EN / PCM: Typed Text or Voice Note)
       │
       ▼ (If Voice: ASR Transcription + Editable Transcript Box + Privacy Cleanup)
Intent Classifier (TF-IDF char_wb 3-5 + Logistic Regression; compared w/ Fine-Tuned HF Encoder)
       │
       ▼ (Predicted Intent + Query)
Intent-Boosted Retriever (Top-3 Passage IDs + Scoped Amendment Links across PDFs & CSV)
       │
       ▼
Grounded Answer Generator (Cited Claims + Next Steps + Missing-Info Check in Chosen Language)

Key Results Summary
Intent Classification (20 held-out test items, family-disjoint splits): TF-IDF (char_wb 3–5) + Logistic Regression achieved 0.8111 macro-F1 (0.9000 validation macro-F1) and was deployed for fast, low-overhead CPU routing alongside the submitted fine-tuned Hugging Face encoder (distilbert-base-multilingual-cased).
End-to-End Evaluation (12 held-out bilingual pairs / 24 prompts):
Evidence recall@3: 0.9333 (20 answerable/partial prompts)
Supported answers: 20 / 20
Handling unknowns: 6 / 8 (partial/unanswerable prompts)
Cross-language consistency: 12 / 12 pairs
Voice Audit (4 recordings: 2 EN, 2 PCM): 2 / 4 raw transcripts preserved all key facts; 4 / 4 succeeded after pre-submission review in the editable transcript box.
Quick Start
Install dependencies:
pip install -r requirements.txt

Launch the Gradio app:
python app.py

Train & compare classifiers:
python train_and_compare_classifiers.py --data data/bilingual_intent_dataset.csv

Recompute evaluation metrics:
python run_evaluation.py

Repository Contents
app.py — Main Gradio application entry point (typed text, audio upload/voice flow, editable transcript, citations, and session trace).
campusdesk_rag.py — Passage chunking, intent-boosted retrieval, amendment linking, and grounded answer generation.
campusdesk_speech_privacy.py — Speech-to-text hook, editable transcript workflow, text fallback, and temporary audio cleanup.
train_and_compare_classifiers.py — Trains and evaluates the TF-IDF + Logistic Regression baseline and fine-tuned Hugging Face encoder.
data/ — LVUT bursary notices (DOC-001 to DOC-007), fee schedule (DOC-008), source_manifest.csv, and bilingual_intent_dataset.csv (120 requests).
artifacts/encoder/ — Saved fine-tuned Hugging Face encoder checkpoint, tokenizer, and label_map.json.
eval/ — Saved gold answers, outputs, per-case scores for all 24 prompts, and 4 voice audit records.
technical_report.wordformat — 2–4 page technical report covering design choices, classifier comparison, failure traces, and privacy controls.CampusDeskampusDesk
