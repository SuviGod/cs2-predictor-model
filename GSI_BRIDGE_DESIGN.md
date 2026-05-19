# CS2 GSI Kafka Bridge — Design Document

> **Purpose of this file:** complete design for the `cs2-gsi-bridge` application.
> This application is the first stage of the real-time inference pipeline.
> It receives raw HTTP POST payloads from CS2 Game State Integration, validates
> and filters them, and forwards actionable events to a Kafka topic for
> downstream consumption by the Spark streaming inference app.

---

## 1. Role in the system

```
CS2 game client
    │  HTTP POST (GSI JSON)
    ▼
cs2-gsi-bridge                ← THIS APPLICATION
    │  Kafka message (raw JSON string, key = provider.steamid)
    ▼
Kafka topic: cs2.gsi.events
    │
    ▼
cs2-predictor-inference       ← Spark Streaming app (separate repo)
    │
    ▼
Kafka topic: cs2.gsi.predictions
```

CS2's Game State Integration (GSI) sends HTTP POST requests to a configured
endpoint on every meaningful state change during a match. The payload is a JSON
object (see `gsi-example.txt` for a full example). The bridge's only job is to
gate these events and forward the ones that represent valid, live-round game
states.

The bridge deliberately does **no feature computation**. All domain logic lives
in the Spark inference app. The bridge is stateless and thin.

---

## 2. Technology stack

### Decided

| Layer | Choice |
| --- | --- |
| Language | Java 17 |
| Build | Apache Maven |
| HTTP server | **Javalin 6.x** (embedded Jetty) |
| JSON | Jackson 2.x (parse + forward; no schema binding needed) |
| Kafka | `kafka-clients` (plain producer; no Spring Kafka) |
| Config | YAML via Jackson (`jackson-dataformat-yaml`) |
| Logging | SLF4J + Logback (no Spark classpath to conflict with) |

### Deliberately rejected

- **Spring Boot.** Overkill for a single POST endpoint. Brings heavy
  auto-configuration, classpath scanning, and a larger jar. Javalin + Jetty
  gives the same embedded HTTP server with ~100 lines of setup.
- **Vert.x / Netty directly.** Non-blocking I/O is unnecessary here; CS2 sends
  one GSI POST every ~0.5–2 seconds from a single game client. Jetty's
  blocking model is perfectly adequate.
- **Spring Kafka.** `kafka-clients` is already a direct dependency. Spring Kafka
  adds a layer over it with no benefit when the producer logic is 20 lines.

---

## 3. Architecture

### Module layout

```
cs2-gsi-bridge/
├── pom.xml
├── CLAUDE.md                                  # this file
├── config/
│   └── bridge-config.yaml                     # default config
└── src/
    ├── main/java/com/cs2predictor/gsibridge/
    │   ├── GsiBridgeApplication.java           # entry point; wires server + producer
    │   ├── config/                             # YAML config records
    │   │   ├── BridgeConfig.java               # root record
    │   │   ├── ServerConfig.java               # port, endpointPath, authToken
    │   │   ├── KafkaProducerConfig.java        # bootstrapServers, topic, acks
    │   │   └── ConfigLoader.java
    │   ├── http/
    │   │   └── GsiHttpServer.java              # Javalin setup; POST /gsi handler
    │   ├── filter/
    │   │   └── GsiEventFilter.java             # decides if a payload is actionable
    │   └── kafka/
    │       └── GsiEventProducer.java           # wraps KafkaProducer<String, String>
    └── test/java/com/cs2predictor/gsibridge/
        └── filter/
            └── GsiEventFilterTest.java         # unit tests for filter logic
```

### Request flow (per GSI POST)

```
POST /gsi (raw JSON body)
    │
    ├─ 1. Auth check: auth.token == config.server.authToken ?
    │      No  → 403 Forbidden (log WARN, no Kafka publish)
    │
    ├─ 2. Actionability filter (GsiEventFilter.isActionable):
    │      - map field present?
    │      - map.phase == "live"?
    │      - allplayers field present and non-empty?
    │      - map.mode == "competitive"? (configurable, default true)
    │      No  → 204 No Content (silently drop, no Kafka publish)
    │
    └─ 3. Kafka publish:
           key   = provider.steamid  (routes all events from same server to same partition)
           value = raw JSON string (unchanged)
           → 204 No Content on success
           → 500 on Kafka send failure (log ERROR)
```

---

## 4. GSI event filtering logic

A message is **actionable** if ALL of the following hold:

| Check | Field | Reason |
| --- | --- | --- |
| Map object present | `map != null` | Menu/lobby messages have no `map` |
| Match is live | `map.phase == "live"` | Rejects warmup, halftime, gameover |
| Player data present | `allplayers != null && !allplayers.isEmpty()` | Spectator-only or invalid payloads |
| Competitive mode | `map.mode == "competitive"` | Optional; rejects deathmatch, casual (configurable) |

Messages that pass this filter but have `round.phase == "freezetime"` or
`round.phase == "over"` are **forwarded to Kafka** unchanged. The Spark
inference app decides which phases to predict on; the bridge does not need
to understand round lifecycle. This keeps the bridge dumb and the prediction
logic in one place.

The example "menu" message from the task description is rejected by the
**map field present** check — it has no `map` node.

---

## 5. Kafka message format

Each published Kafka record:

| Field | Value |
| --- | --- |
| Topic | `config.kafka.topic` (e.g. `cs2.gsi.events`) |
| Key | `provider.steamid` (String) |
| Value | Raw GSI JSON body (String, UTF-8) |
| Headers | none |

Using `provider.steamid` as the key ensures Kafka routes all messages from the
same game client to the same partition. The Spark consumer groups by this key
for stateful session processing — correct per-partition ordering is required
for the stateful prev3 computation to work.

---

## 6. Implementation steps

### ⬜ Step 1: HTTP server bootstrap

Minimal Javalin server that starts up, registers a POST handler on the
configured path, logs each request, and returns 204.

**Files:**
- `pom.xml` — Javalin, Jackson, SLF4J/Logback, JUnit 5 dependencies
- `GsiBridgeApplication.java` — `main()`: load config, start `GsiHttpServer`
- `config/BridgeConfig.java`, `ServerConfig.java`, `KafkaProducerConfig.java`,
  `ConfigLoader.java` — YAML records
- `config/bridge-config.yaml` — default config with inline comments
- `http/GsiHttpServer.java` — `Javalin.create(...)`, `app.post(path, ctx -> ...)`

### ⬜ Step 2: Auth token validation

Read `auth.token` from the request body JSON. Reject with 403 if it does not
match `config.server.authToken`. Uses Jackson `ObjectMapper` to parse just
the `auth` node (no need to deserialize the full GSI structure).

**Files added:**
- Auth check added to `GsiHttpServer` POST handler
- `GsiEventFilterTest` — test with valid + invalid token

### ⬜ Step 3: Actionability filter

Implement `GsiEventFilter.isActionable(String json)`. Parses the JSON with
Jackson `JsonNode` (tree model — no POJO binding). Checks the four conditions
listed in Section 4.

**Files added:**
- `filter/GsiEventFilter.java` — `public static boolean isActionable(JsonNode root)`
- `GsiEventFilterTest` extended — test with menu message, warmup message,
  valid live-round message, message without allplayers

### ⬜ Step 4: Kafka producer

Implement `GsiEventProducer` wrapping `KafkaProducer<String, String>`. Send is
asynchronous with a callback that logs errors. Producer is created once at
startup and closed on shutdown via `Javalin.events(e -> e.serverStopped(...)`.

Extract `provider.steamid` from the JSON node as the Kafka key.

**Files added:**
- `kafka/GsiEventProducer.java` — `send(String key, String json)`,
  `close()`

**Integration smoke-test:**
Start the bridge with a local Kafka (e.g. Redpanda in Docker), POST the
`gsi-example.txt` payload, verify a message appears on the topic.

---

## 7. Configuration reference

Default `bridge-config.yaml`:

```yaml
server:
  port: 8080
  endpointPath: "/gsi"
  authToken: "PredictionModelSecretToken2026"
  requireCompetitiveMode: true    # set false to allow non-competitive

kafka:
  bootstrapServers: "localhost:9092"
  topic: "cs2.gsi.events"
  acks: "1"                       # "all" for stronger durability guarantee
  lingerMs: 5                     # small batching window (ms)
  compressionType: "lz4"
```

All keys are required; unknown keys cause a startup failure.

CS2 GSI configuration lives in the game client, not here.
A typical `gamestate_integration_cs2predictor.cfg` placed in
`<cs2-install>/game/csgo/cfg/`:

```
"CS2 Predictor"
{
    "uri"               "http://127.0.0.1:8080/gsi"
    "timeout"           "5.0"
    "buffer"            "0.1"
    "throttle"          "0.5"
    "heartbeat"         "10.0"
    "auth"
    {
        "token"         "PredictionModelSecretToken2026"
    }
    "data"
    {
        "provider"          "1"
        "map"               "1"
        "map_round_wins"    "1"
        "round"             "1"
        "player_id"         "1"
        "player_state"      "1"
        "allplayers_id"     "1"
        "allplayers_state"  "1"
        "allplayers_match_stats" "1"
        "bomb"              "1"
        "phase_countdowns"  "1"
    }
}
```

The `buffer: 0.1` and `throttle: 0.5` settings control GSI send frequency.
`0.5` means CS2 sends at most one payload per 0.5 seconds.

---

## 8. Constraints and gotchas

### Auth token is in the request body, not a header
CS2 GSI always sends `auth` as a JSON field, not an HTTP Authorization header.
Do not attempt to validate via a servlet filter or Javalin before handler —
you need to parse the body first.

### The body is a POST with `Content-Type: application/x-www-form-urlencoded`
(or sometimes `application/json` depending on CS2 version). Read the raw body
as a string via `ctx.body()` — do not rely on Javalin's form parsing.

### `previously` and `added` fields are diff-only
GSI optimises bandwidth by sending `previously` (values that just changed from)
and `added` (new keys). The `allplayers` map in the top-level body always
contains the **current** full state. The bridge forwards the full payload;
the inference app handles `previously` if needed.

### Player SteamIDs in `allplayers` are numeric strings
Keys like `"308"`, `"312"` in the example are actual (potentially truncated)
SteamIDs or bot IDs as assigned by the server. They are stable within a match
session but not guaranteed globally unique.

### Kafka send is async; bridge response is not end-to-end ack
The bridge returns 204 as soon as the Kafka `send()` call is submitted, not
after the broker acks. The callback logs errors; no retry logic is implemented.
For a competitive broadcast use case, `acks=all` and retries could be added.

### Graceful shutdown
Javalin's server stop event must call `GsiEventProducer.close()` to flush
in-flight Kafka messages before the process exits.

---

## 9. Related documents

- `gsi-example.txt` — sample GSI payload (in the trainer repo)
- `INFERENCE_APP_DESIGN.md` — downstream Spark Streaming consumer (trainer repo)
- `PARQUET_SCHEMA.md` — training feature schema (trainer repo); inference must
  produce exactly these column names
