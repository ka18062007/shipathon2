import json
import uuid
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from .agent import generate_from_brief


app = FastAPI(title="Document Creation Agent", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.get("/.well-known/agent.json")
async def agent_card():
    with open("AgentCard.json") as f:
        return json.load(f)


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/")
async def jsonrpc_handler(request: Request):
    """JSON-RPC 2.0 handler for Nasiko/router communication (message/send)."""
    body = await request.json()
    rpc_id = body.get("id")
    method = body.get("method")

    if method != "message/send":
        return {
            "jsonrpc": "2.0",
            "id": rpc_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    parts = body.get("params", {}).get("message", {}).get("parts", [])
    user_text = ""
    for part in parts:
        if part.get("kind") == "text" or part.get("type") == "text":
            user_text = part.get("text", "")
            break

    if not user_text:
        return {
            "jsonrpc": "2.0",
            "id": rpc_id,
            "error": {"code": -32602, "message": "No text found in message parts"},
        }

    result = generate_from_brief(user_text)

    return {
        "jsonrpc": "2.0",
        "id": rpc_id,
        "result": {
            "kind": "message",
            "messageId": str(uuid.uuid4()),
            "role": "agent",
            "parts": [{"kind": "text", "text": json.dumps(result)}],
        },
    }


class BriefRequest(BaseModel):
    brief: str


@app.post("/generate")
async def generate(req: BriefRequest):
    if not (req.brief or "").strip():
        raise HTTPException(status_code=400, detail="brief is required")
    return generate_from_brief(req.brief)

