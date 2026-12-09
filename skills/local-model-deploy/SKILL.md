---
name: local-model-deploy
description: Generate a production-ready local model service (FastAPI + ONNX Runtime) with batching, health checks and a Dockerfile.
triggers:
  - deploy model
  - model serving
  - fastapi model
  - onnx runtime server
  - inference api
  - model api
  - docker model
dependencies:
  - fastapi
  - uvicorn
  - onnxruntime
  - numpy
version: 0.1.0
---

# local-model-deploy

## When to use

Use this skill when you need to turn a trained/exported model into a
**local, callable inference service** — a FastAPI app around ONNX Runtime
with a `/predict` endpoint, health checks, basic batching, and a Dockerfile
so it ships the same way everywhere. This is the standard "wrap my model in
an API" step for prototypes and small production services.

## Procedure

1. **Generate the service scaffold** with this skill's generator, pointing at
   your `.onnx` model and naming the I/O tensors.
2. **Inspect the generated `app.py`** — adjust preprocessing / postprocessing
   to match your model (e.g. normalization, label decoding).
3. **Run locally**: `uvicorn app:app --host 0.0.0.0 --port 8000`.
4. **Smoke test**: `GET /health` returns `200 {"status":"ok"}`;
   `POST /predict` with a sample input returns the expected output shape.
5. **Enable batching** if throughput matters: the generator includes a
   simple background batch queue so concurrent requests are folded into one
   ONNX Runtime call.
6. **Containerize**: build the generated `Dockerfile` and verify the endpoint
   inside the container.
7. **Production hardening** (out of MVP scope but listed): add auth, rate
   limiting, metrics (Prometheus), request logging, graceful shutdown, and a
   readiness probe that loads the model before serving.

## Example

```bash
python scripts/generate_service.py model.onnx ./service --input input --output output
cd service
pip install fastapi uvicorn onnxruntime numpy
uvicorn app:app --port 8000
# in another shell:
curl http://localhost:8000/health
```

## Generated layout

```
service/
├── app.py           # FastAPI app: /health, /predict, optional batching
├── Dockerfile       # python:3.11-slim + pip install + uvicorn
└── requirements.txt # fastapi, uvicorn, onnxruntime, numpy
```

## Common pitfalls

- **Model not loaded at startup** — load the ONNX session inside a lifespan
  handler / module import, not per request (reloading every call is 100x
  slower).
- **Input shape/dtype mismatch** — validate request arrays against the
  model's expected input shape/dtype and return `422` on mismatch.
- **No health check** — without `/health`, orchestrators (k8s, ECS) can't tell
  when the model is ready. Return `200` only after the session is loaded.
- **Batching without timeouts** — a batch queue that waits forever to fill
  adds latency; use a max wait (e.g. 10 ms) to flush partial batches.
- **Forgetting CORS** — browser frontends can't call the API without it.
- **Serving fp32 only** — accept both fp16/fp32 and cast to the model's dtype.

## Verification

```bash
pip install onnx  # tests only need onnx + stdlib to validate generated code
python tests/test_deploy.py   # prints PASS on success
```

The test validates the generated `app.py` parses and contains the expected
routes — it does not start a server, so it runs without fastapi installed.
