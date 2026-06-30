"""FastAPI application entry point."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.agent import SHLAgent
from app.catalog import load_catalog
from app.config import HOST, PORT
from app.schemas import ChatRequest, ChatResponse, HealthResponse

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

agent: SHLAgent | None = None
STATIC_DIR = Path(__file__).resolve().parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    global agent
    logger.info("Loading SHL catalog and building retrieval index...")
    assessments = load_catalog()
    agent = SHLAgent(assessments)
    logger.info("Service ready with %d assessments", len(assessments))
    yield
    agent = None


app = FastAPI(
    title="SHL Assessment Recommender",
    description="Conversational agent for SHL Individual Test Solutions",
    version="1.0.0",
    lifespan=lifespan,
)

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
async def chat_ui():
    """Serve the web chat interface."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    if agent is None:
        raise HTTPException(status_code=503, detail="Service starting")
    return HealthResponse(status="ok")


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    if agent is None:
        raise HTTPException(status_code=503, detail="Service starting")
    if not request.messages:
        raise HTTPException(status_code=400, detail="messages cannot be empty")

    messages = [msg.model_dump() for msg in request.messages]
    if len(messages) > 8:
        raise HTTPException(status_code=400, detail="Maximum 8 turns allowed")

    return await agent.process_chat(messages)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host=HOST, port=PORT, reload=False)
