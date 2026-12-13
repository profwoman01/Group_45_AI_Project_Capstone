%%writefile campusdesk_speech_privacy.py
from dataclasses import dataclass
import hashlib
from typing import Optional


@dataclass
class PrivacyConfig:
    store_raw_audio: bool = False
    store_transcripts_in_session_only: bool = True

    @property
    def retention_policy_note(self) -> str:
        audio_rule = "Raw audio is discarded immediately after processing." if not self.store_raw_audio else "Raw audio may be retained."
        tx_rule = "Transcripts remain in the active session only." if self.store_transcripts_in_session_only else "Transcripts may be logged."
        return f"{audio_rule} {tx_rule}"


@dataclass
class SubmissionTrace:
    input_mode: str
    selected_reply_language: str
    raw_transcript: str
    edited_transcript: str
    transcript_was_edited: bool
    fallback_used: bool
    final_submitted_query: str


class SpeechAndPrivacyManager:
    def __init__(self, privacy_config: PrivacyConfig):
        self.privacy_config = privacy_config

    def transcribe_for_review(
        self,
        audio_path: Optional[str],
        spoken_lang_hint: str = "pcm",
        manual_fallback_text: Optional[str] = None,
    ) -> dict:
        audio_sha256 = None
        if audio_path:
            with open(audio_path, "rb") as f:
                audio_sha256 = hashlib.sha256(f.read()).hexdigest()

            # Replace this stub with your actual ASR model (e.g., Whisper / speech-to-text)
            raw_transcript = f"[Sample ASR transcript ({spoken_lang_hint}) for uploaded/recorded audio]"
            return {
                "raw_transcript": raw_transcript,
                "editable_transcript": raw_transcript,
                "audio_sha256": audio_sha256,
                "fallback_used": False,
                "status_note": "Voice note processed in memory (no raw audio stored).",
                "privacy_status": self.privacy_config.retention_policy_note,
            }

        fallback_text = (manual_fallback_text or "").strip()
        return {
            "raw_transcript": "",
            "editable_transcript": fallback_text,
            "audio_sha256": None,
            "fallback_used": bool(fallback_text),
            "status_note": "No audio provided; using typed text fallback." if fallback_text else "No audio or fallback text provided.",
            "privacy_status": self.privacy_config.retention_policy_note,
        }

    def finalize_submission(
        self,
        typed_question: Optional[str],
        raw_transcript: Optional[str],
        edited_transcript: Optional[str],
        reply_language: str = "pcm",
        audio_sha256: Optional[str] = None,
        fallback_used: bool = False,
    ) -> SubmissionTrace:
        raw_t = (raw_transcript or "").strip()
        edited_t = (edited_transcript or "").strip()
        typed_q = (typed_question or "").strip()

        if edited_t:
            final_q = edited_t
            input_mode = "voice_fallback" if fallback_used else ("voice" if audio_sha256 else "text")
        else:
            final_q = typed_q
            input_mode = "text"

        return SubmissionTrace(
            input_mode=input_mode,
            selected_reply_language=reply_language,
            raw_transcript=raw_t,
            edited_transcript=edited_t,
            transcript_was_edited=bool(raw_t and edited_t and raw_t != edited_t),
            fallback_used=fallback_used,
            final_submitted_query=final_q,
        )