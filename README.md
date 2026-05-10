# SHL Assessment Recommender

A conversational FastAPI agent that recommends SHL assessments from the product catalog.

## Quick Start

### 1. Setup

```bash
pip install -r requirements.txt
```

Copy the catalog JSON into the project root:
```bash
cp path/to/shl_product_catalog.json .
```

Set your Anthropic API key:
```bash
export ANTHROPIC_API_KEY=sk-ant-...
```

### 2. Run locally

```bash
uvicorn main:app --reload --port 8000
```

### 3. Test

```bash
# Health check
curl http://localhost:8000/health

# Chat
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [
      {"role": "user", "content": "I am hiring a Java developer, mid-level, 4 years experience"}
    ]
  }'
```

### 4. Evaluate against sample traces

```bash
# Extract conversations first
unzip sample_conversations.zip

python eval.py --url http://localhost:8000 --traces GenAI_SampleConversations/
```

## Deploy to Render

1. Push code + catalog JSON to a GitHub repo
2. Create a new Web Service on render.com
3. Set `ANTHROPIC_API_KEY` as an environment variable
4. Build command: `pip install -r requirements.txt`
5. Start command: `uvicorn main:app --host 0.0.0.0 --port $PORT`

## Deploy with Docker

```bash
docker build -t shl-recommender .
docker run -p 8000:8000 -e ANTHROPIC_API_KEY=sk-ant-... shl-recommender
```

## API Reference

### GET /health
```json
{"status": "ok"}
```

### POST /chat

Request:
```json
{
  "messages": [
    {"role": "user", "content": "..."},
    {"role": "assistant", "content": "..."}
  ]
}
```

Response:
```json
{
  "reply": "Here are 5 assessments...",
  "recommendations": [
    {"name": "Java 8 (New)", "url": "https://www.shl.com/...", "test_type": "K"}
  ],
  "end_of_conversation": false
}
```

## Architecture

See `APPROACH.md` for full design rationale.

```
main.py        — FastAPI app, request/response models
agent.py       — Conversational agent orchestration + LLM calls
catalog.py     — Catalog loader, TF-IDF retriever, context formatter
eval.py        — Local evaluation harness (trace replay + behavior probes)
```
