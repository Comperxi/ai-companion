"""Character persona: settings loading, prompt assembly, language control, speech text cleanup."""
from .language import LanguageState, detect_lang, explicit_request
from .loader import Example, Persona, load_persona
from .prompt import (Conversation, PromptBuilder, PromptBundle, Turn, build_system_prompt, estimate_tokens,
                     padded_system)
from .speech import MOODS, DisplayStream, SpeechStream, clean_display, find_mood, to_speech

__all__ = [
    "MOODS", "Conversation", "DisplayStream", "Example", "LanguageState", "Persona", "PromptBuilder", "PromptBundle",
    "SpeechStream", "Turn", "build_system_prompt", "clean_display", "detect_lang", "estimate_tokens",
    "explicit_request", "find_mood", "load_persona", "padded_system", "to_speech",
]
