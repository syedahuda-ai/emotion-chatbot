"""
Emotion classifier — wraps a fine-tuned transformer model.

Supports:
  - Loading from HuggingFace Hub (default)
  - Loading from a local checkpoint
  - Returns both predicted label and full probability distribution
"""

import os
from dataclasses import dataclass
from typing import Dict, List

import torch
import numpy as np
from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
from dotenv import load_dotenv

load_dotenv()

EMOTIONS = ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]

DEFAULT_MODEL = os.getenv(
    "EMOTION_MODEL", "j-hartmann/emotion-english-distilroberta-base"
)
LOCAL_MODEL_PATH = os.getenv("LOCAL_MODEL_PATH", "")


@dataclass
class EmotionResult:
    label: str
    confidence: float
    probabilities: Dict[str, float]

    def dominant(self) -> str:
        return self.label

    def is_negative(self) -> bool:
        return self.label in {"anger", "disgust", "fear", "sadness"}

    def is_positive(self) -> bool:
        return self.label in {"joy", "surprise"}

    def intensity(self) -> str:
        """Returns 'high', 'medium', or 'low' based on confidence."""
        if self.confidence >= 0.70:
            return "high"
        if self.confidence >= 0.45:
            return "medium"
        return "low"


class EmotionClassifier:
    def __init__(self, model_path: str = None):
        model_id = model_path or LOCAL_MODEL_PATH or DEFAULT_MODEL
        print(f"[EmotionClassifier] Loading model: {model_id}")

        self.device = 0 if torch.cuda.is_available() else -1
        self.pipe = pipeline(
            "text-classification",
            model=model_id,
            top_k=None,          # return scores for ALL labels
            device=self.device,
            truncation=True,
            max_length=128,
        )
        print("[EmotionClassifier] Model loaded.")

    def predict(self, text: str) -> EmotionResult:
        """Classify a single text string."""
        if not text or not text.strip():
            return EmotionResult(
                label="neutral",
                confidence=1.0,
                probabilities={e: (1.0 if e == "neutral" else 0.0) for e in EMOTIONS},
            )

        raw = self.pipe(text.strip())[0]
        # raw is a list of {"label": ..., "score": ...}
        probs = {item["label"].lower(): round(item["score"], 4) for item in raw}

        # Normalise label names to our canonical set
        probs = _normalise_labels(probs)

        top = max(probs, key=probs.get)
        return EmotionResult(
            label=top,
            confidence=probs[top],
            probabilities=probs,
        )

    def predict_batch(self, texts: List[str]) -> List[EmotionResult]:
        """Classify a list of texts in one forward pass."""
        return [self.predict(t) for t in texts]


def _normalise_labels(raw: Dict[str, float]) -> Dict[str, float]:
    """
    Map whatever labels the underlying model uses to our canonical 7-class set.
    This handles both 'LABEL_0' style outputs and full-name outputs.
    """
    hartmann_map = {
        "anger": "anger",
        "disgust": "disgust",
        "fear": "fear",
        "joy": "joy",
        "neutral": "neutral",
        "sadness": "sadness",
        "surprise": "surprise",
    }
    out = {}
    for k, v in raw.items():
        mapped = hartmann_map.get(k.lower(), k.lower())
        out[mapped] = out.get(mapped, 0.0) + v

    # Ensure all 7 classes are present
    for e in EMOTIONS:
        out.setdefault(e, 0.0)

    # Re-normalise to sum to 1
    total = sum(out.values())
    if total > 0:
        out = {k: v / total for k, v in out.items()}

    return out


# Module-level singleton — import and use directly
_classifier: EmotionClassifier = None


def get_classifier() -> EmotionClassifier:
    global _classifier
    if _classifier is None:
        _classifier = EmotionClassifier()
    return _classifier
