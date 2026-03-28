# Emotion-Aware Chatbot

A conversational chatbot that detects the emotional state of the user in real-time and adapts its tone, vocabulary, and response style accordingly.

---

## Features

- Real-time emotion detection from text (Joy, Sadness, Anger, Fear, Surprise, Disgust, Neutral)
- Rolling emotion state manager with weighted history across conversation turns
- Response adapter that shifts tone, length, and vocabulary per emotion
- REST API built with FastAPI
- Streamlit frontend for demo and testing
- Fine-tuning pipeline on GoEmotions / ISEAR datasets

---

## Project Structure

```
emotion-chatbot/
├── src/
│   ├── classifier/        # Emotion classification model
│   │   ├── model.py       # Fine-tuned transformer wrapper
│   │   ├── train.py       # Training + fine-tuning script
│   │   └── dataset.py     # Dataset loading and preprocessing
│   ├── state/
│   │   └── manager.py     # Emotion state manager (rolling window)
│   ├── adapter/
│   │   └── response.py    # Response adapter (tone, style, prompt injection)
│   └── api/
│       └── app.py         # FastAPI server
├── frontend/
│   └── app.py             # Streamlit chat UI
├── data/                  # Place downloaded datasets here
├── models/                # Saved model checkpoints
├── notebooks/
│   └── explore.ipynb      # EDA and experiment notebook
├── tests/
│   └── test_all.py        # Unit tests
├── requirements.txt
├── .env.example
└── README.md
```

---

## Quickstart

### 1. Clone and install

```bash
git clone https://github.com/YOUR_USERNAME/emotion-chatbot.git
cd emotion-chatbot
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Set up environment variables

```bash
cp .env.example .env
# Edit .env — add your OpenAI API key (optional, for GPT response generation)
```

### 3. Run with pre-trained classifier (no fine-tuning needed)

The system uses `j-hartmann/emotion-english-distilroberta-base` from HuggingFace by default — it downloads automatically on first run.

```bash
# Start the API
uvicorn src.api.app:app --reload --port 8000

# In a new terminal, start the frontend
streamlit run frontend/app.py
```

Open http://localhost:8501 in your browser.

### 4. Fine-tune on your own data (optional)

```bash
# Downloads GoEmotions and fine-tunes for 3 epochs
python src/classifier/train.py --epochs 3 --batch_size 16 --output_dir models/
```

---

## How It Works

1. **Classifier** — Each user message is passed through a fine-tuned DistilRoBERTa model that outputs a probability distribution over 7 emotion classes.
2. **State Manager** — A rolling window of the last 4 turns is maintained. Recent turns are weighted more heavily via exponential decay, producing a smoothed emotional state vector.
3. **Response Adapter** — The dominant emotion maps to a response strategy (tone, length, vocabulary constraints). This is injected as a system prompt prefix before calling the LLM.

---

## Emotion → Response Strategy

| Emotion  | Tone              | Length   | Style             |
|----------|-------------------|----------|-------------------|
| Joy      | Warm, enthusiastic| Normal   | Upbeat, informal  |
| Sadness  | Empathetic, gentle| Longer   | Validating, soft  |
| Anger    | Calm, measured    | Shorter  | Neutral, no friction |
| Fear     | Reassuring, clear | Structured | Simple, grounding |
| Surprise | Engaged, curious  | Normal   | Reflective        |
| Disgust  | Respectful, calm  | Normal   | Non-judgmental    |
| Neutral  | Informative       | Normal   | Standard          |

---

## API Endpoints

| Method | Endpoint        | Description                     |
|--------|-----------------|---------------------------------|
| POST   | `/chat`         | Send a message, get adapted reply |
| GET    | `/emotion`      | Get current emotion state        |
| DELETE | `/session`      | Reset conversation session       |
| GET    | `/health`       | Health check                     |

### Example request

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"session_id": "user123", "message": "I am so frustrated with this bug!"}'
```

---

## Datasets

- [GoEmotions](https://huggingface.co/datasets/go_emotions) — 58k Reddit comments, 28 labels (auto-downloaded)
- [ISEAR](https://www.unige.ch/cisa/research/materials-and-online-research/research-material/) — 7 emotion classes, clinical/survey origin

---

## Requirements

- Python 3.9+
- 4 GB RAM minimum (8 GB recommended for fine-tuning)
- GPU optional but speeds up fine-tuning ~10x
