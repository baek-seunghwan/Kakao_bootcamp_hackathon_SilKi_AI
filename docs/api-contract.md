# API contract

JSON fields use camelCase on the WebSocket boundary. Audio uses binary frames.
Unknown message types receive a recoverable `error` event.

## Authentication and session start

Spring issues a short-lived asymmetric JWT containing `sub`, `storeId`, `aud`,
`exp`, and `jti`. After opening `/ai/ws`, the client must send this message within
three seconds:

```json
{
  "type": "session.start",
  "accessToken": "<signed JWT>",
  "basedOnCartVersion": 12,
  "cartItems": []
}
```

FastAPI validates `aud=ai-ws`, binds the token's `storeId` to the connection,
creates a new `sessionId`, and replies with `session.ready`. Reconnection always
creates a new `sessionId`. P1 accepts only the configured RS*/ES* algorithms.
The token should expire within a few minutes; Spring keeps the signing private
key and AI receives only the public verification key. Redis-backed one-time `jti`
consumption is P2.

## Audio and turn events

Audio frames are raw PCM: 16,000 Hz, mono, signed 16-bit little-endian. A useful
frame size is 20 ms (640 bytes); larger chunks are internally reframed.

```json
{"type":"turn.started","sessionId":"...","turnId":"...","basedOnCartVersion":12}
{"type":"stt.partial","sessionId":"...","turnId":"...","text":"차갑고"}
{"type":"turn.final","sessionId":"...","turnId":"...","text":"차갑고 안 단 음료","reason":"silence"}
```

Every asynchronous turn event carries both identifiers. Search work captures the
turn's cart-version snapshot, so a slow response cannot be attached to a later
turn.

`semanticEpd` only helps CLOVA produce transcription segments. FastAPI's Turn
Manager owns finalization: normally after 1.5 seconds of silence, or after at
most 2.5 seconds when the latest transcript looks incomplete. It flushes CLOVA
with a non-zero `seqId` and `epFlag=true` before emitting `turn.final`.

Candidate response:

```json
{
  "type": "menu.candidates",
  "sessionId": "...",
  "turnId": "...",
  "basedOnCartVersion": 12,
  "searchQuery": "차갑고 당도가 낮은 음료",
  "attributes": {
    "category": null,
    "temperature": "ice",
    "sweetness": "low",
    "caffeine": null,
    "flavorTags": [],
    "excludedTags": ["달콤"]
  },
  "degraded": false,
  "candidates": [
    {
      "menuId": "42",
      "name": "아이스티 제로",
      "description": "무가당 아이스티",
      "score": 0.81,
      "matchedAttributes": ["temperature", "sweetness"]
    }
  ]
}
```

The UI must compare `basedOnCartVersion` with its current authoritative version
and ask the user to confirm a candidate before calling Spring's cart API.

After a confirmed cart update, send the complete new context:

```json
{
  "type": "cart.context",
  "sessionId": "...",
  "basedOnCartVersion": 13,
  "cartItems": [{"menuId":"42","quantity":1,"optionIds":[]}]
}
```

Close cleanly with `{"type":"session.end","sessionId":"..."}`.

If no candidate reaches the configured threshold, AI returns `no_match` with
the same `sessionId`, `turnId`, `basedOnCartVersion`, `searchQuery`, `attributes`,
and `degraded` fields. A Gemini timeout, provider error, or invalid schema is not
a session failure: AI uses the final STT plus deterministic extraction and sets
`degraded=true` on `menu.candidates` or `no_match`.

An `error` contains `sessionId` when a session exists, an optional `turnId`, a
machine-readable `code`, and `retryable`. Contract codes are:

- `authentication_failed`, `session_start_timeout`, `protocol_error`
- `audio_format_invalid`, `clova_unavailable`, `internal_error`
- reserved business signals: `gemini_degraded`, `no_match`,
  `stale_cart_context`

Gemini degradation and an empty search result are normally represented by the
typed candidate/no-match events rather than a separate `error`.

## Reindex

Spring calls this internal-only endpoint after its menu transaction commits:

```http
POST /ai/internal/v1/stores/{storeId}/reindex
X-Internal-API-Key: <service secret>
Content-Type: application/json
```

```json
{
  "menuIds": ["42", "43"],
  "sourceRevision": 105,
  "reason": "menu.updated"
}
```

AI reads the authoritative PostgreSQL menu rows and updates only its embedding
table. Duplicate or older revisions are acknowledged without reprocessing.

For P1, `menuIds` records which rows triggered the notification, but AI always
reads and republishes the complete current store snapshot. This prevents an
out-of-order callback from losing an older committed menu change while retaining
store-level revision idempotency. Rows that were deleted or became unavailable
cause their embeddings to be deleted. Calls are made after the menu transaction
commits, are retried by Spring, and never roll back that transaction. P2 may add
true menu-level payload upsert/delete after adopting per-item ordering semantics.

The P1 source relation defaults to `public.menus` and must expose:

| Column | Required semantics |
| --- | --- |
| `store_id`, `menu_id` | TEXT, UUID, or integer identifier; unique as a pair |
| `name`, `description` | menu display/search text |
| `category` | nullable canonical category |
| `temperature` | nullable `ice` or `hot` |
| `sweetness` | nullable `low`, `medium`, or `high` |
| `caffeine` | nullable `none`, `low`, or `normal` |
| `flavor_tags` | `TEXT[]` |
| `is_available` | boolean sale availability |

AI needs `SELECT` only on this relation and read/write permission only on
`ai.menu_embeddings` and `ai.reindex_state`. Price and inventory are deliberately
not copied into the candidate contract; Spring revalidates them at cart update.
