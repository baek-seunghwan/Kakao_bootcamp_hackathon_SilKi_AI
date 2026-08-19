# Silki AI

Silki AI is an independently implemented FastAPI service for real-time Korean
speech transcription and semantic menu recommendation.

```text
React ── WSS /ai/ws ──> FastAPI ── gRPC ──> CLOVA Speech
                              │
                              ├──> Gemini query refinement
                              └──> Sentence embedding ──> PostgreSQL + pgvector
```

Spring Boot remains the source of truth for menus, carts, prices, availability,
and orders. This service returns candidates only; it never confirms an order or
mutates a cart.

## P1 behavior

- Raw PCM streaming: 16 kHz, mono, signed 16-bit little-endian.
- Application-owned turn lifecycle with 1.5 s silence and a maximum 2.5 s wait
  for an incomplete Korean utterance.
- Separate `sessionId` and `turnId` on every asynchronous event.
- Gemini `gemini-3.5-flash-lite` only refines final STT into `search_query` and
  menu attributes. Invalid, slow, or failed responses fall back to deterministic
  extraction and set `degraded=true`.
- Store-isolated pgvector search over menu name, description, category, and tags.
- Spring-triggered, revision-safe reindexing from the authoritative menu table.
- Short-lived Spring-signed access tokens with audience `ai-ws`.

Redis-backed one-time `jti` consumption is intentionally left for P2.

## Repository layout

```text
silki_ai/                 FastAPI application and runtime composition
  websocket_api.py        WSS session orchestration and event contracts
  clova.py                CLOVA Speech gRPC provider adapter
  turn_manager.py         application-owned utterance finalization
  nlp.py                  STT-to-search intent normalization and fallback
  recommendation.py       embedding and candidate retrieval orchestration
  pgvector_store.py       store-isolated pgvector search
  reindex.py              Spring-triggered menu embedding synchronization
prompts/                  Gemini query-refinement prompt
evals/                    deterministic evaluation data and runner
experiments/              non-production experiment workspace
proto/                    official CLOVA protocol setup instructions
tests/                    offline unit and contract tests
```

“Intent” in this repository means search-query and menu-attribute extraction.
It does not mean selecting a menu, changing a cart, or confirming an order.

## Required configuration

Keep real values in a local `.env` or the deployment Secret Manager; never put
them in source control.

| Value | Environment variable | Provider/owner |
| --- | --- | --- |
| CLOVA streaming Secret Key | `SILKI_AI_CLOVA_SECRET_KEY` | Naver Cloud CLOVA Speech Basic long-sentence domain |
| CLOVA gRPC target | `SILKI_AI_CLOVA_GRPC_TARGET` | Fixed default: `clovaspeech-gw.ncloud.com:50051` |
| Gemini API key | `SILKI_AI_GEMINI_API_KEY` | Google AI Studio / Gemini API |
| Spring JWT verification public key | `SILKI_AI_JWT_PUBLIC_KEY` | Full-stack/Spring team |
| Spring-to-AI shared secret | `SILKI_AI_INTERNAL_API_KEY` | Generate and share through Secret Manager |
| PostgreSQL connection URL | `SILKI_AI_DATABASE_URL` | Cloud/database team |

CLOVA streaming does not require a CSR Client ID or a long-sentence Invoke URL.
The Spring signing private key must remain in Spring; AI receives only its public
verification key. The public embedding model does not require a Hugging Face token.

## Local setup

Requirements: Python 3.11+, Docker, a CLOVA Speech Basic long-sentence domain,
and a Gemini API key.

```bash
cp .env.example .env
docker compose up -d postgres
python -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
```

Copy Naver Cloud's current official `nest.proto` from its streaming API guide,
place it at `proto/nest.proto`, and generate the client:

```bash
python scripts/generate_clova_proto.py
```

The Docker build intentionally requires `proto/nest.proto` and generates the
Python stubs inside the image. A fresh clone therefore fails fast at build time
until the official protocol file is supplied, instead of producing an image
whose WebSocket fails only at runtime.

The embedding model is public and needs no API key. For production, either bake
its cache into the image or permit Hugging Face download egress/cache and set
`SILKI_AI_EMBEDDING_PRELOAD=true`.

Run the API:

```bash
uvicorn silki_ai.app:app --reload
```

Health endpoints are available at `/health/live` and `/health/ready`. The public
WebSocket path is `/ai/ws`; infrastructure should route this path to FastAPI with
WebSocket upgrade enabled.

Readiness requires the PostgreSQL source/AI tables, JWT public key, CLOVA Secret
Key, generated CLOVA protocol stubs, and the internal reindex credential. A
missing Gemini key does not make the service unready because the deterministic
`degraded=true` path is an intentional availability fallback.

## Integration

- [WebSocket and reindex contract](docs/api-contract.md)
- [Full-stack and cloud handoff](docs/team-handoff.md)
- [CLOVA proto setup](proto/README.md)

## Verification

```bash
pytest
ruff check .
```

Tests use fakes and do not call CLOVA, Gemini, or PostgreSQL unless an explicit
integration environment is configured.

Legacy MySQL/Qdrant order, owner, and cart endpoints are not exposed by this
service. Their physical removal is a separate P2 cleanup only for deployments
that still contain the deprecated code.
