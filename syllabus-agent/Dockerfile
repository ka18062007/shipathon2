FROM python:3.11-slim

WORKDIR /app

COPY AgentCard.json .
COPY src/ src/

RUN pip install --no-cache-dir \
    fastapi>=0.110.0 \
    uvicorn>=0.29.0 \
    openai>=1.57.0 \
    pydantic>=2.0.0

ENV PYTHONUNBUFFERED=1

CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "5000"]
