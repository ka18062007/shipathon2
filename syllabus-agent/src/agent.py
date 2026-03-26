import os
import json
import re
from openai import OpenAI


def _get_client():
    """Return (client, model) — supports Azure OpenAI, OpenRouter, and OpenAI."""
    api_key = os.getenv("AZURE_OPENAI_APIKEY") or os.getenv("AZURE_OPENAI_API_KEY")
    endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
    deployment = os.getenv("AZURE_OPENAI_MODEL")
    if api_key and endpoint and deployment:
        return OpenAI(
            api_key=api_key,
            base_url=f"{endpoint.rstrip('/')}/openai/deployments/{deployment}",
            default_query={"api-version": "2024-12-01-preview"},
        ), deployment

    if os.getenv("OPENROUTER_API_KEY"):
        return OpenAI(
            api_key=os.getenv("OPENROUTER_API_KEY"),
            base_url="https://openrouter.ai/api/v1",
        ), os.getenv("OPENROUTER_MODEL", "nvidia/nemotron-3-super-120b-a12b:free")

    if os.getenv("OPENAI_API_KEY"):
        return OpenAI(api_key=os.getenv("OPENAI_API_KEY")), "gpt-4o-mini"

    return None, None


def _fallback_parse(user_prompt: str) -> dict:
    """Regex-based parser when no API keys are configured."""
    m = re.search(r"\b([A-Z]{2,4}\d{3})\b", user_prompt or "")
    course_code = m.group(1) if m else None

    topics = []
    if ":" in (user_prompt or ""):
        after = (user_prompt.split(":", 1)[1] or "").strip()
        topics = [p.strip() for p in re.split(r"[,;\n]", after) if p.strip()]

    return dict(course_code=course_code, course_name=None, topics=topics, confidence=0.1)


def parse_syllabus_prompt(user_prompt: str) -> dict:
    """Extract course code and topics from a raw user prompt."""
    client, model = _get_client()
    if client is None:
        return _fallback_parse(user_prompt)

    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a syllabus parser for IIT Delhi courses.\n"
                        "Extract the course code and list of syllabus topics.\n"
                        "Return ONLY valid JSON:\n"
                        '{"course_code":"MTL101","course_name":"Mathematics I",'
                        '"topics":["Integration","Differential Equations"],"confidence":0.95}\n'
                        "If course code is missing, set it to null. If topics are missing, set to []."
                    ),
                },
                {"role": "user", "content": user_prompt},
            ],
            response_format={"type": "json_object"},
            max_completion_tokens=8192,
        )
        raw = (resp.choices[0].message.content or "").strip()
        if raw.startswith("```"):
            lines = raw.split("\n")[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            raw = "\n".join(lines)
        if not raw:
            return _fallback_parse(user_prompt)
        return json.loads(raw)
    except Exception:
        return _fallback_parse(user_prompt)
