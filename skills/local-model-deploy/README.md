# local-model-deploy

Turn an ONNX model into a **local inference service** — a generated FastAPI
app with `/health`, `/predict`, optional batching, and a Dockerfile. No
hand-wiring required.

## Install (to run the generated service)

```bash
pip install fastapi uvicorn onnxruntime numpy
```

(`tests/` only needs `onnx` + stdlib — it validates the generated code
without starting a server.)

## Quick start

```bash
python scripts/generate_service.py model.onnx ./service --input input --output output
cd service
uvicorn app:app --port 8000
curl http://localhost:8000/health
```

## What gets generated

```
service/
├── app.py            # FastAPI app: /health, /predict, optional batch queue
├── Dockerfile        # python:3.11-slim + deps + uvicorn entrypoint
├── requirements.txt  # fastapi, uvicorn, onnxruntime, numpy
└── model.onnx        # copied from your source model
```

## Files

| Path | Purpose |
|------|---------|
| `SKILL.md` | Agent-facing instructions |
| `scripts/generate_service.py` | Generator for `app.py` + `Dockerfile` + `requirements.txt` |
| `examples/` | Invocation example |
| `tests/test_deploy.py` | Validates generated code parses & has the expected routes |
