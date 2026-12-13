import gradio as gr
from campusdesk_speech_privacy import PrivacyConfig, SpeechAndPrivacyManager

privacy_cfg = PrivacyConfig(store_raw_audio=False, store_transcripts_in_session_only=True)
speech_mgr = SpeechAndPrivacyManager(privacy_config=privacy_cfg)


def on_transcribe(audio_filepath, spoken_lang, fallback_text):
    res = speech_mgr.transcribe_for_review(
        audio_path=audio_filepath,
        spoken_lang_hint=spoken_lang,
        manual_fallback_text=fallback_text,
    )
    return (
        res["raw_transcript"],
        res["editable_transcript"],
        res["audio_sha256"] or "",
        int(res["fallback_used"]),
        f"{res['status_note']}\n\n{res['privacy_status']}",
    )


def on_submit(typed_q, raw_t, edited_t, reply_lang, audio_hash, fallback_flag):
    trace = speech_mgr.finalize_submission(
        typed_question=typed_q,
        raw_transcript=raw_t,
        edited_transcript=edited_t,
        reply_language=reply_lang,
        audio_sha256=audio_hash or None,
        fallback_used=bool(int(fallback_flag or 0)),
    )
    # Replace this call with your classifier + retriever + grounded generator pipeline
    # predicted_intent = clf.predict([trace.final_submitted_query])[0]
    # response = answer_question(trace.final_submitted_query, predicted_intent, lang=trace.selected_reply_language)
    trace_summary = {
        "input_mode": trace.input_mode,
        "reply_language": trace.selected_reply_language,
        "raw_transcript": trace.raw_transcript,
        "edited_transcript": trace.edited_transcript,
        "transcript_was_edited": trace.transcript_was_edited,
        "fallback_used": trace.fallback_used,
        "final_query": trace.final_submitted_query,
    }
    answer_preview = (
        f"[Reply Language: {trace.selected_reply_language}] Query received: '{trace.final_submitted_query}'"
    )
    return answer_preview, trace_summary


with gr.Blocks(title="CampusDesk AI — LVUT Bursary Helpdesk") as demo:
    gr.Markdown("# CampusDesk AI (LVUT Bursary Helpdesk)")
    gr.Markdown(f"**Privacy & Data Note:** {privacy_cfg.retention_policy_note}")

    with gr.Row():
        reply_lang = gr.Radio(choices=["en", "pcm"], value="pcm", label="Reply Language (en = English, pcm = Nigerian Pidgin)")
        spoken_lang = gr.Dropdown(choices=["en", "pcm"], value="pcm", label="Spoken Audio Language Hint")

    typed_input = gr.Textbox(label="Type Question (English or Nigerian Pidgin — also serves as text fallback)", lines=2)

    with gr.Row():
        audio_input = gr.Audio(sources=["microphone", "upload"], type="filepath", label="Voice Note (Permitted Test Audio Only)")
        transcribe_btn = gr.Button("1. Transcribe Voice Note")

    raw_transcript_box = gr.Textbox(label="Raw ASR Transcript (Audit Record)", interactive=False)
    editable_transcript_box = gr.Textbox(label="Editable Transcript (Review & Fix Before Submitting)", interactive=True)
    audio_hash_state = gr.Textbox(visible=False)
    fallback_state = gr.Textbox(value="0", visible=False)
    status_box = gr.Textbox(label="Transcription & Privacy Status", lines=3, interactive=False)

    submit_btn = gr.Button("2. Submit Question to CampusDesk AI", variant="primary")
    answer_out = gr.Textbox(label="Grounded Answer & Citations", lines=6)
    trace_out = gr.JSON(label="Session Turn Trace")

    transcribe_btn.click(
        on_transcribe,
        inputs=[audio_input, spoken_lang, typed_input],
        outputs=[raw_transcript_box, editable_transcript_box, audio_hash_state, fallback_state, status_box],
    )
    submit_btn.click(
        on_submit,
        inputs=[typed_input, raw_transcript_box, editable_transcript_box, reply_lang, audio_hash_state, fallback_state],
        outputs=[answer_out, trace_out],
    )

if __name__ == "__main__":
    demo.launch(share=True)