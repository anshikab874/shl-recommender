"""
SHL Assessment Recommender — FastAPI Service
POST /chat  — stateless conversational recommender
GET  /health — readiness check
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
from dotenv import load_dotenv
load_dotenv()
import logging

from agent import SHLAgent

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="SHL Assessment Recommender", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Single shared agent instance (stateless — catalog loaded once at startup)
agent = SHLAgent()


# ── Request / Response models ──────────────────────────────────────────────────

class Message(BaseModel):
    role: str   # "user" | "assistant"
    content: str

class ChatRequest(BaseModel):
    messages: List[Message]

class Recommendation(BaseModel):
    name: str
    url: str
    test_type: str

class ChatResponse(BaseModel):
    reply: str
    recommendations: List[Recommendation]
    end_of_conversation: bool


# ── Endpoints ──────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    if not request.messages:
        raise HTTPException(status_code=400, detail="messages cannot be empty")

    # Enforce turn cap — evaluator hard limit is 8 turns (user + assistant combined)
    if len(request.messages) > 8:
        return ChatResponse(
            reply="This conversation has exceeded the maximum length. Please start a new session.",
            recommendations=[],
            end_of_conversation=True,
        )

    try:
        result = agent.chat(request.messages)
        return ChatResponse(**result)
    except Exception as e:
        logger.exception("Agent error")
        raise HTTPException(status_code=500, detail=str(e))
