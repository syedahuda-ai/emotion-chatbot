"""
Dataset utilities — loads and preprocesses GoEmotions for fine-tuning.

GoEmotions has 28 labels. We collapse them into our 7-class schema.
"""

from datasets import load_dataset
import pandas as pd
from typing import Tuple

# Mapping from GoEmotions 28-class labels → our 7-class schema
GO_EMOTIONS_MAP = {
    # Joy
    "admiration": "joy", "amusement": "joy", "excitement": "joy",
    "gratitude": "joy", "joy": "joy", "love": "joy",
    "optimism": "joy", "pride": "joy", "relief": "joy",
    # Sadness
    "disappointment": "sadness", "grief": "sadness", "remorse": "sadness",
    "sadness": "sadness",
    # Anger
    "anger": "anger", "annoyance": "anger", "disapproval": "anger",
    # Fear
    "fear": "fear", "nervousness": "fear",
    # Disgust
    "disgust": "disgust", "embarrassment": "disgust",
    # Surprise
    "confusion": "surprise", "curiosity": "surprise", "realization": "surprise",
    "surprise": "surprise",
    # Neutral
    "neutral": "neutral", "caring": "neutral", "desire": "neutral",
    "approval": "neutral",
}

LABEL2ID = {
    "anger": 0, "disgust": 1, "fear": 2,
    "joy": 3, "neutral": 4, "sadness": 5, "surprise": 6,
}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}


def load_go_emotions(split: str = "train"):
    """
    Load GoEmotions from HuggingFace and collapse to 7-class schema.
    Returns a HuggingFace Dataset with 'text' and 'label' columns.
    """
    raw = load_dataset("go_emotions", "simplified", split=split)

    def collapse(example):
        # GoEmotions can have multiple labels per example — take the first
        go_labels = [raw.features["labels"].feature.int2str(l) for l in example["labels"]]
        mapped = [GO_EMOTIONS_MAP.get(l, "neutral") for l in go_labels]
        # Majority vote (or just first label if single)
        final = max(set(mapped), key=mapped.count)
        return {"label": LABEL2ID[final]}

    dataset = raw.map(collapse)
    dataset = dataset.rename_column("text", "text")
    dataset = dataset.select_columns(["text", "label"])
    return dataset


def get_label_names():
    return list(LABEL2ID.keys())
