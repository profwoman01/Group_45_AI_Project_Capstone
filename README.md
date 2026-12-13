# Project Capstone Group 45 
# CampusDesk AI — Bilingual Bursary Helpdesk## 
# Fictional Nigerian Institution, Lagoon Valley University of Technology (LVUT)
# ArchitectureOverview```[Typed / Voice Input (EN / PCM)]      
# (if voice: ASR -> Editable Transcript)[Intent Classifier: TF-IDF + Logistic Regression]       
# (predicted intent guides retrieval + boosts amendment/relevant chunks)[Passage Retriever: Top-3 chunks with stable IDs (doc_id	title	format	date	version)]    
# (grounded synthesis + Predicted_Intent amendment override + unknown/partial check)[Answer + [A][B] Citations + Source Passages in Chosen Language]```## Quick Start
# 1. Install dependencies: `pip install pandas scikit-learn transformers torch gradio`
# 2. Train & compare classifiers (80/20/20 split by `family_id`): `python train_classifiers.py`
# 3. Launch Gradio app: `python app.py`## Privacy NoteAll bursary notices and student queries are synthetic test data for the capstone project. Voice recordings and transcripts are processed locally/in-session and are not persisted externally.
