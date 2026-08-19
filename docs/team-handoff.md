# Team handoff

## Full-stack

- Capture and resample microphone audio to the documented PCM format.
- Obtain a short-lived AI access token from Spring, then connect directly to
  `/ai/ws`; Spring does not proxy audio.
- Treat AI results as candidates only. Revalidate price, stock, and availability
  against Spring before updating the cart.
- Send the latest complete cart context after confirmation and reject stale
  `basedOnCartVersion` results.
- Call the internal reindex endpoint after menu commits and retry failures without
  rolling back the menu transaction.
- Treat `menuIds` as trigger metadata in P1: AI refreshes the full current store
  snapshot, so callback delivery may be retried without partial-revision loss.

## Cloud

- Route WSS `/ai/ws` to FastAPI and preserve WebSocket Upgrade headers.
- Restrict `/ai/internal/*` to Spring-to-AI network traffic.
- Enable pgvector. Grant AI read-only access to Spring's menu table and read/write
  access to AI embedding/revision tables.
- Allow egress to CLOVA Speech on TCP 50051 and Gemini over HTTPS.
- Either bake `jhgan/ko-sroberta-multitask` into the image, or allow Hugging Face
  download egress and attach a persistent model cache. Set
  `SILKI_AI_EMBEDDING_PRELOAD=true` in production so readiness is not followed by
  a slow first-request model download.
- Inject CLOVA, Gemini, internal API, database, and JWT verification secrets from
  the platform secret manager.
- Set the proxy idle timeout beyond the maximum voice session and monitor active
  sockets, stage latency, provider failures, and degraded fallbacks.

Raw audio is processed in memory and is not persisted.

## API contract decisions to freeze before integration

- JWT algorithm, public-key delivery/rotation, optional issuer, and token TTL
- camelCase JSON schemas in `docs/api-contract.md`
- PCM little-endian framing and the FE AudioWorklet/resampling implementation
- integer `basedOnCartVersion` increment rules in Spring
- authoritative menu relation/column mapping and monotonic `sourceRevision`
- candidate fields: `menuId`, `name`, `description`, `score`,
  `matchedAttributes`
- shared error handling, retry behavior, and stale-cart UX
- reconnect behavior: always request a new token/session and resend the latest
  complete cart context

## P1 (MVP)

- direct FE-to-FastAPI WSS and CLOVA Speech gRPC streaming
- Spring-signed short-lived AI access-token verification
- `sessionId`/`turnId` correlation and application-owned Turn Manager
- 1.5-second normal silence and 2.5-second incomplete-utterance threshold
- Gemini structured query refinement with deterministic degraded fallback
- store-isolated PostgreSQL/pgvector top-three candidates
- revision-safe Spring-triggered reindexing
- candidate confirmation and authoritative cart/menu revalidation in Spring

## P2 (later)

- Redis one-time `jti` consumption and token replay prevention
- menu-level payload upsert/delete synchronization if DB reads are unsuitable
- personalized VAD and richer sentence-completion logic
- automated threshold/attribute-weight tuning and expanded evaluation datasets
- shared session metadata for horizontal scaling and detailed dashboards
- physical deletion of any deprecated MySQL/Qdrant/order API remnants
