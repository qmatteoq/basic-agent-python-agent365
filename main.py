"""Basic AI agent using LangChain + LangGraph with Azure OpenAI.

Mirrors the .NET basic-agent sample: a FastAPI web app that exposes
POST /api/sessions and POST /api/chat and serves a chat UI from wwwroot/.
The agent calls Microsoft Learn MCP tools to answer questions about
Microsoft technologies.
"""
from __future__ import annotations

import os
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from azure.identity import DefaultAzureCredential, get_bearer_token_provider
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_openai import AzureChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import create_react_agent
from pydantic import BaseModel

from user_pool import SimulatedUser, UserPool

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
load_dotenv()

AZURE_OPENAI_ENDPOINT = os.environ.get(
    "AZURE_OPENAI_ENDPOINT", "https://agentcon2025-resource.openai.azure.com/"
)
AZURE_OPENAI_DEPLOYMENT_NAME = os.environ.get(
    "AZURE_OPENAI_DEPLOYMENT_NAME", "gpt-4.1"
)
AZURE_OPENAI_API_VERSION = os.environ.get(
    "AZURE_OPENAI_API_VERSION", "2024-10-21"
)

MCP_ENDPOINT = "https://learn.microsoft.com/api/mcp"

SYSTEM_PROMPT = (
    "You are a helpful AI assistant with access to Microsoft Learn documentation. "
    "When answering questions about Microsoft technologies, Azure, .NET, or other "
    "Microsoft products, use the Microsoft Learn search tools to find accurate, "
    "up-to-date information from the official documentation. "
    "Be concise, clear, and helpful in your responses."
)

BASE_DIR = Path(__file__).resolve().parent


# ----------------------------------------------------------------------------
# Session storage
# ----------------------------------------------------------------------------
@dataclass
class SessionData:
    thread_id: str
    user: SimulatedUser


sessions: dict[str, SessionData] = {}
checkpointer = MemorySaver()


# ----------------------------------------------------------------------------
# Lifespan: build the LangGraph agent (with MCP tools) once at startup
# ----------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    # DefaultAzureCredential -> bearer token provider for Azure OpenAI.
    credential = DefaultAzureCredential()
    token_provider = get_bearer_token_provider(
        credential, "https://cognitiveservices.azure.com/.default"
    )

    llm = AzureChatOpenAI(
        azure_endpoint=AZURE_OPENAI_ENDPOINT,
        azure_deployment=AZURE_OPENAI_DEPLOYMENT_NAME,
        api_version=AZURE_OPENAI_API_VERSION,
        azure_ad_token_provider=token_provider,
    )

    # Connect to the Microsoft Learn MCP server (streamable HTTP transport).
    mcp_client = MultiServerMCPClient(
        {
            "microsoft_learn": {
                "url": MCP_ENDPOINT,
                "transport": "streamable_http",
            }
        }
    )
    tools = await mcp_client.get_tools()

    agent = create_react_agent(
        model=llm,
        tools=tools,
        prompt=SystemMessage(content=SYSTEM_PROMPT),
        checkpointer=checkpointer,
    )

    app.state.agent = agent
    app.state.user_pool = UserPool.load(BASE_DIR / "users.csv")
    app.state.mcp_client = mcp_client

    try:
        yield
    finally:
        # MultiServerMCPClient does not require explicit cleanup; sessions are
        # created per-call. Nothing to dispose here.
        pass


app = FastAPI(lifespan=lifespan)


# ----------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------
class ChatRequest(BaseModel):
    message: str
    sessionId: str | None = None


# ----------------------------------------------------------------------------
# Routes
# ----------------------------------------------------------------------------
@app.post("/api/sessions")
async def create_session() -> dict[str, Any]:
    session_id = str(uuid.uuid4())
    user: SimulatedUser = app.state.user_pool.pick_random()
    sessions[session_id] = SessionData(thread_id=session_id, user=user)
    return {
        "sessionId": session_id,
        "userId": user.user_id,
        "userName": user.user_name,
        "userEmail": user.user_email,
    }


@app.post("/api/chat")
async def chat(request: ChatRequest) -> dict[str, Any]:
    if not request.message or not request.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    if request.sessionId and request.sessionId in sessions:
        data = sessions[request.sessionId]
        session_id = request.sessionId
    else:
        session_id = str(uuid.uuid4())
        user = app.state.user_pool.pick_random()
        data = SessionData(thread_id=session_id, user=user)
        sessions[session_id] = data

    config = {"configurable": {"thread_id": data.thread_id}}
    result = await app.state.agent.ainvoke(
        {"messages": [HumanMessage(content=request.message)]},
        config=config,
    )

    reply_text = ""
    if result and result.get("messages"):
        last = result["messages"][-1]
        reply_text = getattr(last, "content", "") or ""

    return {
        "reply": reply_text,
        "sessionId": session_id,
        "userId": data.user.user_id,
        "userName": data.user.user_name,
        "userEmail": data.user.user_email,
    }


# ----------------------------------------------------------------------------
# Static chat UI (wwwroot/index.html)
# ----------------------------------------------------------------------------
wwwroot = BASE_DIR / "wwwroot"


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(wwwroot / "index.html")


app.mount("/", StaticFiles(directory=str(wwwroot), html=True), name="static")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=5000, reload=False)
