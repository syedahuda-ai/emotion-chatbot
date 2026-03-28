"""
Response Adapter

Maps the detected emotion state to a response strategy, then generates
a reply using either OpenAI GPT (if API key is set) or a rule-based
template system (fallback, no API key required).
"""

import os
from dataclasses import dataclass
from typing import List, Dict, Optional

from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-3.5-turbo")

# ─────────────────────────────────────────────
# Emotion → Response Strategy
# ─────────────────────────────────────────────

@dataclass
class ResponseStrategy:
    emotion: str
    tone_description: str
    system_prompt_prefix: str
    max_tokens: int
    temperature: float


STRATEGIES: Dict[str, ResponseStrategy] = {
    "joy": ResponseStrategy(
        emotion="joy",
        tone_description="warm and enthusiastic",
        system_prompt_prefix=(
            "The user appears to be in a joyful, positive mood. "
            "Match their energy — be warm, enthusiastic, and upbeat. "
            "Use informal, friendly language. Celebrate their positivity."
        ),
        max_tokens=200,
        temperature=0.8,
    ),
    "sadness": ResponseStrategy(
        emotion="sadness",
        tone_description="empathetic and gentle",
        system_prompt_prefix=(
            "The user appears to be feeling sad or distressed. "
            "Respond with genuine empathy and warmth. Validate their feelings before offering any advice. "
            "Use gentle, soft language. Avoid being dismissive or overly cheerful. "
            "Take your time — longer responses are appropriate here."
        ),
        max_tokens=300,
        temperature=0.6,
    ),
    "anger": ResponseStrategy(
        emotion="anger",
        tone_description="calm and de-escalating",
        system_prompt_prefix=(
            "The user appears frustrated or angry. "
            "Stay calm and measured. Do NOT use language that could escalate tension. "
            "Acknowledge their frustration briefly, then focus on being constructively helpful. "
            "Keep responses concise — don't over-explain. Avoid exclamation marks."
        ),
        max_tokens=180,
        temperature=0.4,
    ),
    "fear": ResponseStrategy(
        emotion="fear",
        tone_description="reassuring and clear",
        system_prompt_prefix=(
            "The user appears anxious or fearful. "
            "Respond in a grounding, reassuring way. Use simple, clear language — avoid jargon. "
            "Structure your response clearly so it's easy to follow. "
            "Be steady and calm. Provide concrete, actionable information where possible."
        ),
        max_tokens=250,
        temperature=0.5,
    ),
    "surprise": ResponseStrategy(
        emotion="surprise",
        tone_description="engaged and curious",
        system_prompt_prefix=(
            "The user seems surprised or caught off-guard. "
            "Engage with curiosity. Reflect back what seems surprising. "
            "Be natural and conversational."
        ),
        max_tokens=200,
        temperature=0.7,
    ),
    "disgust": ResponseStrategy(
        emotion="disgust",
        tone_description="respectful and calm",
        system_prompt_prefix=(
            "The user seems to be expressing disgust or strong disapproval. "
            "Respond respectfully and without judgment. "
            "Acknowledge their feelings neutrally. Stay factual and composed."
        ),
        max_tokens=200,
        temperature=0.5,
    ),
    "neutral": ResponseStrategy(
        emotion="neutral",
        tone_description="informative",
        system_prompt_prefix=(
            "The user is in a neutral, calm state. "
            "Respond in a clear, helpful, and informative way."
        ),
        max_tokens=200,
        temperature=0.7,
    ),
}

ESCALATION_PREFIX = (
    "IMPORTANT: The user has shown sustained negative emotion across several turns. "
    "Be especially attentive and empathetic. "
    "If distress seems serious, gently acknowledge it and suggest they might find it helpful "
    "to talk to someone they trust. Do NOT be alarming — stay warm and supportive.\n\n"
)

BASE_SYSTEM_PROMPT = (
    "You are a helpful, emotionally intelligent conversational assistant. "
    "You adapt your tone and style based on the emotional state of the user. "
    "Always be respectful, honest, and genuinely helpful.\n\n"
)

# ─────────────────────────────────────────────
# Rule-based fallback (no OpenAI key required)
# ─────────────────────────────────────────────

FALLBACK_RESPONSES = {
    "joy": [
        "That's wonderful to hear! I'm happy to help — what would you like to explore?",
        "Great! Let's dive in. What's on your mind?",
    ],
    "sadness": [
        "I'm sorry to hear you're going through a tough time. I'm here to help however I can. What's going on?",
        "That sounds really difficult. Take your time — I'm listening.",
    ],
    "anger": [
        "I understand this is frustrating. Let's work through it together. What's the main issue?",
        "That sounds annoying. Let me help you sort this out.",
    ],
    "fear": [
        "It's okay — let's take this step by step. What's worrying you most?",
        "I understand this feels uncertain. Let me try to help clarify things.",
    ],
    "surprise": [
        "That does sound unexpected! Tell me more about what happened.",
        "Interesting — I'd like to understand more. What's going on?",
    ],
    "disgust": [
        "I hear you — that sounds like a frustrating situation. How can I help?",
        "That's understandable. Let's see what we can do.",
    ],
    "neutral": [
        "Sure, I can help with that. What would you like to know?",
        "Happy to help. What's on your mind?",
    ],
}

_fallback_counters: Dict[str, int] = {}


def _fallback_response(emotion: str) -> str:
    options = FALLBACK_RESPONSES.get(emotion, FALLBACK_RESPONSES["neutral"])
    idx = _fallback_counters.get(emotion, 0) % len(options)
    _fallback_counters[emotion] = idx + 1
    return options[idx]


# ─────────────────────────────────────────────
# Main adapter
# ─────────────────────────────────────────────

class ResponseAdapter:
    def __init__(self):
        self.use_openai = bool(OPENAI_API_KEY)
        if self.use_openai:
            from openai import OpenAI
            self.client = OpenAI(api_key=OPENAI_API_KEY)
            print(f"[ResponseAdapter] Using OpenAI model: {OPENAI_MODEL}")
        else:
            print("[ResponseAdapter] No OpenAI key — using rule-based fallback responses.")

    def generate(
        self,
        user_message: str,
        emotion: str,
        conversation_history: List[Dict[str, str]],
        trajectory: Optional[str] = None,
    ) -> str:
        strategy = STRATEGIES.get(emotion, STRATEGIES["neutral"])

        if self.use_openai:
            return self._openai_response(
                user_message, strategy, conversation_history, trajectory
            )
        else:
            return _fallback_response(emotion)

    def _openai_response(
        self,
        user_message: str,
        strategy: ResponseStrategy,
        history: List[Dict[str, str]],
        trajectory: Optional[str],
    ) -> str:
        system = BASE_SYSTEM_PROMPT

        if trajectory == "escalating":
            system += ESCALATION_PREFIX

        system += strategy.system_prompt_prefix

        messages = [{"role": "system", "content": system}]
        messages.extend(history[-6:])  # include last 6 turns for context
        messages.append({"role": "user", "content": user_message})

        response = self.client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=messages,
            max_tokens=strategy.max_tokens,
            temperature=strategy.temperature,
        )
        return response.choices[0].message.content.strip()

    def get_strategy(self, emotion: str) -> ResponseStrategy:
        return STRATEGIES.get(emotion, STRATEGIES["neutral"])


# Module-level singleton
_adapter: ResponseAdapter = None


def get_adapter() -> ResponseAdapter:
    global _adapter
    if _adapter is None:
        _adapter = ResponseAdapter()
    return _adapter
