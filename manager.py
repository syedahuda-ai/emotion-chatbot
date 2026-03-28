"""
Emotion State Manager

Maintains a smoothed emotional state across conversation turns using
a weighted rolling window with exponential decay (recent turns count more).

This prevents the bot from whiplashing between tones when one message
is ambiguous or atypical for the session.
"""

import os
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
from dotenv import load_dotenv

load_dotenv()

EMOTIONS = ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]

WINDOW_SIZE = int(os.getenv("EMOTION_WINDOW_SIZE", 4))
DECAY_FACTOR = float(os.getenv("EMOTION_DECAY_FACTOR", 0.7))


@dataclass
class TurnRecord:
    turn_index: int
    raw_text: str
    predicted_emotion: str
    confidence: float
    probabilities: Dict[str, float]


@dataclass
class SessionState:
    session_id: str
    turns: List[TurnRecord] = field(default_factory=list)
    _window: deque = field(default_factory=lambda: deque(maxlen=WINDOW_SIZE))

    def add_turn(self, record: TurnRecord):
        self.turns.append(record)
        self._window.append(record.probabilities)

    def smoothed_state(self) -> Dict[str, float]:
        """
        Compute a weighted average of recent turn probability distributions.
        Most recent turn has weight decay^0 = 1.0, previous has decay^1, etc.
        """
        if not self._window:
            return {e: (1.0 / len(EMOTIONS)) for e in EMOTIONS}

        history = list(self._window)
        n = len(history)
        weights = [DECAY_FACTOR ** (n - i - 1) for i in range(n)]
        total_weight = sum(weights)

        smoothed = {}
        for emotion in EMOTIONS:
            smoothed[emotion] = sum(
                w * h.get(emotion, 0.0) for w, h in zip(weights, history)
            ) / total_weight

        return smoothed

    def dominant_emotion(self) -> str:
        state = self.smoothed_state()
        return max(state, key=state.get)

    def dominant_confidence(self) -> float:
        state = self.smoothed_state()
        return round(state[self.dominant_emotion()], 4)

    def emotion_trajectory(self) -> Optional[str]:
        """
        Detect if emotion is escalating (getting more negative) or de-escalating.
        Returns 'escalating', 'de-escalating', or None.
        """
        if len(self.turns) < 3:
            return None

        negative_emotions = {"anger", "fear", "sadness", "disgust"}
        recent = [t.predicted_emotion in negative_emotions for t in self.turns[-3:]]

        if all(recent):
            return "escalating"
        if not any(recent):
            return "de-escalating"
        return None

    def turn_count(self) -> int:
        return len(self.turns)

    def last_emotion(self) -> Optional[str]:
        if self.turns:
            return self.turns[-1].predicted_emotion
        return None

    def summary(self) -> dict:
        return {
            "session_id": self.session_id,
            "turn_count": self.turn_count(),
            "dominant_emotion": self.dominant_emotion(),
            "dominant_confidence": self.dominant_confidence(),
            "trajectory": self.emotion_trajectory(),
            "smoothed_state": self.smoothed_state(),
            "last_emotion": self.last_emotion(),
        }


class EmotionStateManager:
    """
    Manages emotion state for multiple concurrent sessions.
    In production, back this with Redis or a database.
    """

    def __init__(self):
        self._sessions: Dict[str, SessionState] = {}

    def get_or_create(self, session_id: str) -> SessionState:
        if session_id not in self._sessions:
            self._sessions[session_id] = SessionState(session_id=session_id)
        return self._sessions[session_id]

    def update(
        self,
        session_id: str,
        text: str,
        predicted_emotion: str,
        confidence: float,
        probabilities: Dict[str, float],
    ) -> SessionState:
        session = self.get_or_create(session_id)
        record = TurnRecord(
            turn_index=session.turn_count(),
            raw_text=text,
            predicted_emotion=predicted_emotion,
            confidence=confidence,
            probabilities=probabilities,
        )
        session.add_turn(record)
        return session

    def get_state(self, session_id: str) -> Optional[SessionState]:
        return self._sessions.get(session_id)

    def reset(self, session_id: str):
        if session_id in self._sessions:
            del self._sessions[session_id]

    def active_sessions(self) -> List[str]:
        return list(self._sessions.keys())


# Module-level singleton
_manager: EmotionStateManager = None


def get_state_manager() -> EmotionStateManager:
    global _manager
    if _manager is None:
        _manager = EmotionStateManager()
    return _manager
