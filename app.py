"""
FastAPI server — REST API for the emotion-aware chatbot.

Endpoints:
  POST /chat          — send a message, get an adapted reply
  GET  /emotion       — get current emotion state for a session
  DELETE /session     — reset a session
  GET  /health        — health check
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Dict, List, Optional

from classifier.model import get_classifier, EmotionResult
from state.manager import get_state_manager, TurnRecord
from adapter.response import get_adapter

app = FastAPI(
    title="Emotion-Aware Chatbot API",
    description="Detects user emotion in real-time and adapts responses accordingly.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory conversation history per session
# In production: replace with Redis or a database
_conversation_history: Dict[str, List[Dict[str, str]]] = {}


# ─────────────────────────────────────────────
# Request / Response schemas
# ─────────────────────────────────────────────

class ChatRequest(BaseModel):
    session_id: str = Field(..., example="user-abc123")
    message: str = Field(..., min_length=1, max_length=2000, example="I'm really frustrated with this!")

class EmotionBreakdown(BaseModel):
    label: str
    confidence: float
    probabilities: Dict[str, float]
    intensity: str

class ChatResponse(BaseModel):
    session_id: str
    reply: str
    emotion: EmotionBreakdown
    smoothed_emotion: str
    smoothed_confidence: float
    trajectory: Optional[str]
    turn: int

class EmotionStateResponse(BaseModel):
    session_id: str
    dominant_emotion: str
    dominant_confidence: float
    trajectory: Optional[str]
    smoothed_state: Dict[str, float]
    turn_count: int
    last_emotion: Optional[str]


# ─────────────────────────────────────────────
# Endpoints
# ─────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok", "version": "1.0.0"}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    classifier = get_classifier()
    state_manager = get_state_manager()
    adapter = get_adapter()

    # 1. Classify emotion
    result: EmotionResult = classifier.predict(req.message)

    # 2. Update session state
    session = state_manager.update(
        session_id=req.session_id,
        text=req.message,
        predicted_emotion=result.label,
        confidence=result.confidence,
        probabilities=result.probabilities,
    )

    # 3. Get smoothed emotional context
    smoothed = session.dominant_emotion()
    smoothed_conf = session.dominant_confidence()
    trajectory = session.emotion_trajectory()

    # 4. Get conversation history for this session
    history = _conversation_history.setdefault(req.session_id, [])

    # 5. Generate adapted response
    reply = adapter.generate(
        user_message=req.message,
        emotion=smoothed,
        conversation_history=history,
        trajectory=trajectory,
    )

    # 6. Update conversation history
    history.append({"role": "user", "content": req.message})
    history.append({"role": "assistant", "content": reply})
    # Keep last 20 messages to avoid token overflow
    _conversation_history[req.session_id] = history[-20:]

    return ChatResponse(
        session_id=req.session_id,
        reply=reply,
        emotion=EmotionBreakdown(
            label=result.label,
            confidence=result.confidence,
            probabilities=result.probabilities,
            intensity=result.intensity(),
        ),
        smoothed_emotion=smoothed,
        smoothed_confidence=smoothed_conf,
        trajectory=trajectory,
        turn=session.turn_count(),
    )


@app.get("/emotion", response_model=EmotionStateResponse)
def get_emotion(session_id: str):
    state_manager = get_state_manager()
    session = state_manager.get_state(session_id)
    if not session:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
    s = session.summary()
    return EmotionStateResponse(**s)


@app.delete("/session")
def reset_session(session_id: str):
    state_manager = get_state_manager()
    state_manager.reset(session_id)
    _conversation_history.pop(session_id, None)
    return {"message": f"Session '{session_id}' reset successfully."}


@app.get("/sessions")
def list_sessions():
    state_manager = get_state_manager()
    return {"sessions": state_manager.active_sessions()}
