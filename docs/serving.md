# Serving a model

## HTTP server (`indecis-serve`)

`indecis-serve` exposes one or more models with the TypeSafe decision API, the one OpenRouter relays. A client written for Jev works by changing only the URL.

```bash
make serve
bin/indecis-serve -model support=model -addr 127.0.0.1:8080

curl -s localhost:8080/api/alpha/decisions -d '{
  "model": "support",
  "state": "My parcel has not arrived",
  "questions": {"topic": {"type": "choice", "instructions": "Topic",
    "criteria": {"delivery": null, "billing": null}}}
}'
```

| Path | Use |
| --- | --- |
| `POST /api/alpha/decisions` | OpenRouter API (`/api/alpha/decision` also accepted) |
| `POST /v1/systemone` | TypeSafe API |
| `GET /api/alpha/models` | served models and their learned questions |
| `POST /v1/embeddings` | OpenAI embeddings API, text models (see [embeddings.md](embeddings.md)) |
| `GET /v1/models` | served models, in OpenAI's format |
| `GET /healthz` | liveness check |

A question named like a learned question goes through the model's head, which is calibrated. Any other question is asked in open mode: its criteria are compared with the state (see [open-categories.md](open-categories.md)). A criterion can carry examples: `{"description": "…", "examples": ["…"]}`. The TypeSafe API already accepts an object as a description; the `examples` field is an indecis convention, which another provider reads as a plain description.

`-model` also accepts a raw backbone such as bekko, which then answers open questions only.

### HTTPS

`-tls-cert` and `-tls-key` name a PEM certificate, with its chain, and its private key. The server then answers HTTPS only, with TLS 1.2 at least. `INDECIS_TLS_CERT` and `INDECIS_TLS_KEY` set the same values.

```bash
bin/indecis-serve -model support=model -addr :8443 -tls-cert tls.crt -tls-key tls.key
```

The server looks at both files once per second at most and reads them again when either changed, so a certificate renewed in place needs no restart: cert-manager rewrites a mounted Secret this way. A renewal that cannot be loaded, such as a certificate written before its key, leaves the previous pair in service and logs a warning. A wrong path or a key that does not match stops the server at startup.

### Container image

Each release publishes `ghcr.io/bornholm/indecis-serve` for amd64 and arm64, tagged with the version (`0.12.0`), its minor (`0.12`) and `latest`. The image holds the server alone, on a distroless base, and runs as a non-root user. It carries no model: mount one and name it with `-model`.

```bash
docker run --rm -p 8080:8080 -v ./model:/models/support:ro \
  ghcr.io/bornholm/indecis-serve -model support=/models/support
```

The image listens on `:8080`; a later `-addr` replaces it.

| Option | Default | Effect |
| --- | --- | --- |
| `-model name=dir` | | served model, repeatable; the first one is the default |
| `-addr` | `127.0.0.1:8080` | listen address |
| `-api-key` | none | requires `Authorization: Bearer <key>` (or `INDECIS_API_KEY`) |
| `-threads` | 0 | maximum cores per request: 0 means all for a text model (a text under 1,024 tokens uses one anyway) and one for an image model |
| `-int8` | true | int8 compute if the CPU has AVX2 (fastest with AVX-VNNI or AVX-512 VNNI); the `compute` line logged at startup names the kernel in use, or says `float32`, for text and image models alike |
| `-max-len` | the model's | tokens read per text |
| `-max-concurrent` | number of cores | decisions in progress; the others wait |
| `-memory-limit` | none | soft memory limit, in MiB |
| `-memory-headroom` | 64 | garbage allowed above the live memory (models, requests in progress) before a collection, in MiB; 0 keeps Go's default, where the heap may double |
| `-memory-idle` | 10s | quiet time after which the memory left by the requests is returned to the system; 0 leaves it to Go |
| `-embed-cache` | 4,096 | option embeddings kept in memory, text and image models |
| `-max-pixels` | 16,777,216 | image models: largest image accepted, in pixels (a quarter for a progressive JPEG) |
| `-max-body` | 4 MiB, 24 with an image model | largest request body, in MiB |
| `-batching` | false | groups simultaneous requests (see [inference.md](inference.md)) |

A complete example, from training to curl: [indecis-email-triage](../../indecis-email-triage).

`-memory-headroom` changes how often memory is reclaimed. By default Go collects garbage when the heap has doubled since the last collection; with hundreds of MB of model weights, or of request buffers under load, that lets as much garbage pile up. indecis-serve collects when about 64 MB of garbage lie above the live memory, and sets that threshold again after each collection: it holds for a compact model, whose memory-mapped weights are not in the heap, as for a raw one. Collections are more frequent, and cost little because weights and buffers hold no pointers. A `GOGC` set in the environment below what the headroom gives is kept, and `GOGC=off` leaves the collector alone. `-memory-headroom 0` restores Go's default.

`-memory-idle` returns memory to the system once no request has run for that long. Without it, a server that embedded a corpus keeps its peak as resident memory: Go only collects when something allocates, and gives freed memory back slowly.

A SigLIP model is served as an image model: the state is the image. See [images.md](images.md).

## Decision provider for genai

The `decision` module exposes an indecis model as an `llm.DecisionClient` of [genai](https://github.com/bornholm/genai) (branch `feat/decision-client`). The same code then queries Jev or a local model:

```go
import _ "github.com/bornholm/indecis/decision"
```

```bash
GENAI_DECISION_PROVIDER=indecis
GENAI_DECISION_INDECIS_MODEL=/path/to/model
```

The adapter follows the same rule as the server: learned questions go through the heads, other questions are asked in open mode. For a learned question, it checks the type, and for a `choice` that the requested options belong to the model's; the distribution is then renormalized over that subset.

A string state is judged as is. An object `{"context": …, "text": …}` gives a pair model a (system prompt, message) pair. Any other value is serialized to JSON. `llm.WithDecisionModel(dir)` picks another model for one call.

The genai `typesafe` and `openrouter` clients are tested against `indecis-serve`.
