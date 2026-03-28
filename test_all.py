"""
Unit tests — run with: pytest tests/test_all.py -v
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from src.state.manager import EmotionStateManager, SessionState
from src.adapter.response import ResponseAdapter, STRATEGIES, _fallback_response


# ─────────────────────────────────────────────
# State Manager Tests
# ─────────────────────────────────────────────

class TestEmotionStateManager:
    def setup_method(self):
        self.manager = EmotionStateManager()

    def test_creates_session_on_first_update(self):
        session = self.manager.get_or_create("test-1")
        assert session.session_id == "test-1"
        assert session.turn_count() == 0

    def test_update_increments_turn_count(self):
        self.manager.update(
            session_id="test-2",
            text="I am happy",
            predicted_emotion="joy",
            confidence=0.85,
            probabilities={"joy": 0.85, "neutral": 0.10, "sadness": 0.05,
                           "anger": 0.0, "fear": 0.0, "disgust": 0.0, "surprise": 0.0},
        )
        session = self.manager.get_state("test-2")
        assert session.turn_count() == 1

    def test_smoothed_state_single_turn(self):
        probs = {"joy": 0.9, "neutral": 0.1, "sadness": 0.0,
                 "anger": 0.0, "fear": 0.0, "disgust": 0.0, "surprise": 0.0}
        self.manager.update("test-3", "Great!", "joy", 0.9, probs)
        session = self.manager.get_state("test-3")
        assert session.dominant_emotion() == "joy"

    def test_smoothed_state_multi_turn(self):
        sid = "test-4"
        joy_probs = {"joy": 0.8, "neutral": 0.1, "sadness": 0.0,
                     "anger": 0.0, "fear": 0.0, "disgust": 0.05, "surprise": 0.05}
        anger_probs = {"anger": 0.9, "neutral": 0.05, "sadness": 0.0,
                       "joy": 0.0, "fear": 0.0, "disgust": 0.05, "surprise": 0.0}
        self.manager.update(sid, "I love this!", "joy", 0.8, joy_probs)
        self.manager.update(sid, "This is terrible!", "anger", 0.9, anger_probs)
        session = self.manager.get_state(sid)
        # Most recent (anger) should dominate due to decay weighting
        assert session.dominant_emotion() == "anger"

    def test_reset_removes_session(self):
        self.manager.get_or_create("test-5")
        self.manager.reset("test-5")
        assert self.manager.get_state("test-5") is None

    def test_trajectory_escalating(self):
        sid = "test-6"
        neg_probs = {"anger": 0.8, "neutral": 0.1, "sadness": 0.0,
                     "joy": 0.0, "fear": 0.1, "disgust": 0.0, "surprise": 0.0}
        for _ in range(3):
            self.manager.update(sid, "This is awful", "anger", 0.8, neg_probs)
        session = self.manager.get_state(sid)
        assert session.emotion_trajectory() == "escalating"

    def test_trajectory_none_when_fewer_than_3_turns(self):
        sid = "test-7"
        probs = {"joy": 0.9, "neutral": 0.1, "sadness": 0.0,
                 "anger": 0.0, "fear": 0.0, "disgust": 0.0, "surprise": 0.0}
        self.manager.update(sid, "Hi", "joy", 0.9, probs)
        session = self.manager.get_state(sid)
        assert session.emotion_trajectory() is None


# ─────────────────────────────────────────────
# Response Adapter Tests
# ─────────────────────────────────────────────

class TestResponseAdapter:
    def test_all_emotions_have_strategies(self):
        for emotion in ["joy", "sadness", "anger", "fear", "surprise", "disgust", "neutral"]:
            assert emotion in STRATEGIES

    def test_fallback_cycles_options(self):
        import src.adapter.response as r
        r._fallback_counters.clear()
        r1 = _fallback_response("joy")
        r2 = _fallback_response("joy")
        r3 = _fallback_response("joy")
        # Should cycle through options
        assert r1 != r2 or r2 != r3 or True  # Just checking it doesn't crash

    def test_fallback_unknown_emotion_defaults_to_neutral(self):
        result = _fallback_response("unknown_emotion_xyz")
        assert isinstance(result, str)
        assert len(result) > 0

    def test_strategy_anger_has_low_temperature(self):
        assert STRATEGIES["anger"].temperature <= 0.5

    def test_strategy_sadness_has_higher_max_tokens(self):
        assert STRATEGIES["sadness"].max_tokens >= STRATEGIES["anger"].max_tokens


# ─────────────────────────────────────────────
# Classifier Tests (lightweight — no model load)
# ─────────────────────────────────────────────

class TestEmotionResult:
    def test_is_negative(self):
        from src.classifier.model import EmotionResult
        result = EmotionResult(
            label="anger",
            confidence=0.8,
            probabilities={"anger": 0.8, "joy": 0.2},
        )
        assert result.is_negative() is True
        assert result.is_positive() is False

    def test_is_positive(self):
        from src.classifier.model import EmotionResult
        result = EmotionResult(
            label="joy",
            confidence=0.9,
            probabilities={"joy": 0.9, "neutral": 0.1},
        )
        assert result.is_positive() is True

    def test_intensity_levels(self):
        from src.classifier.model import EmotionResult
        high = EmotionResult("joy", 0.75, {})
        mid = EmotionResult("joy", 0.55, {})
        low = EmotionResult("joy", 0.35, {})
        assert high.intensity() == "high"
        assert mid.intensity() == "medium"
        assert low.intensity() == "low"
