# Inference speed and memory

indecis runs on CPU, in pure Go, without cgo. On one laptop core (Core Ultra 7 265U), the prompt-injection detector judges a 15-token sentence in 1.1 ms and a 256-token text in 15 ms. A model ready to serve takes 13 to 15 MB of its own memory, and loads in a few milliseconds with its `tokenizer.bin`.

## Measurements

Prompt-injection detector, a8m, one core, measured with `go run ./tools/infbench -model … -int8`:

| | Training forward | Inference path, float32 | int8 and portable SIMD | int8, compacted model | AVX2 activation kernels, `tokenizer.bin` | `ZeroUpper` |
| --- | --- | --- | --- | --- | --- | --- |
| 15 tokens | 10.7 ms | 4.9 ms | 1.5 ms | 1.5 ms | 1.1 ms | 0.87 ms |
| 256 tokens | 79.8 ms | 57.4 ms | 23 ms | 23 ms | 14.7 ms | 13.8 ms |
| Own memory, model ready | 486 MB | 53 MB | 30 MB | 18 MB | 13 MB | 13 MB |
| Peak memory | 1,037 MB | 222 MB | 82 MB | 51 MB | 38 MB | 38 MB |
| File | 289 MB | 289 MB | 289 MB | 58.5 MB | 58.5 MB + 4.4 MB | 58.5 MB + 4.4 MB |

The last two columns are the compacted model, measured on a performance core (`taskset -c 2`); on the same core, the previous code takes 1.6 ms and 19.4 ms. The full model (256,000 tokens) computes as fast and loads in 27 ms with its `tokenizer.bin`, against 470 ms by parsing its `tokenizer.json`; its own memory once ready drops from 28 to 15 MB, its peak from 76 to 45 MB. Spread over all cores, an 89-token text takes 2.5 ms instead of 5.5 ms on one core, a 34-token one 2.0 ms instead of 2.2. A 256-token text takes about 5 ms: there, the wait for the slowest core dominates, the low-power cores computing five times slower than the performance cores.

On the 636-example hand-reviewed reference, the AUC stays at 0.972, and 0.970 for the compacted model. The AVX2 kernels change no metric of the reference.

Clearing the upper AVX registers (`linalg.ZeroUpper`) before the scalar code that follows portable SIMD (last column) takes 7 to 14% off these latencies in int8, measured against the previous code in the same session (15 tokens 1.01 to 0.87 ms, 256 tokens 14.8 to 13.75 ms; the previous column comes from an earlier session), and 1 to 3% in float32, with identical metrics; on a25m in int8, 8 to 10% (256 tokens: 47.7 to 43.2 ms); on redaction (spans questions, int8), 33% at 14 tokens (1.05 to 0.70 ms) and 10% at 506 (31.3 to 28.3 ms). Medians of three runs on the same core, before and after alternated. In training, where the exact GELU runs in float64, a step goes from 5.2 to 1.06 s (a8m, 8 texts of 107 tokens, one core, on battery).

## Settings

`indecis check` reports what speeds up computation on the current machine: portable SIMD in hardware or emulated, vector width, AVX2 and FMA, AVX-VNNI, AVX-512 VNNI, and the int8 kernel in use. It exits with status 1 when SIMD is missing or emulated. From Go: `indecis.DetectHardware()`.

| Option | Effect |
| --- | --- |
| `WithInt8()` | layers computed in int8 when the CPU has AVX-VNNI (Intel since Alder Lake, AMD since Zen 4), AVX-512 VNNI (Xeon since Cascade Lake, used first when both exist; `INDECIS_NOAVX512=1` turns it off) or, failing those, AVX2 (a slower kernel computing the same integer sums: 1.4 to 2.4 times faster than float32 on an EPYC 7282; `INDECIS_INT8=float` turns it off); no effect elsewhere |
| `WithThreads(n)` | maximum number of cores (0: all) |
| `WithMaxLen(n)` | tokens read per text, 256 by default |
| `WithEmbedCache(n)` | keeps the embeddings of open-mode options |
| `WithBatching(w, r)` | groups simultaneous requests (see below) |

Under 32 tokens, a computation stays on one core: waking the others would cost more than it saves. Above that, it spreads over the allowed cores, in slices of rows that shrink with the text, so that a slow core does not hold up the others for long. A computation takes the cores the others leave free, each computation in progress occupying at least one: on a saturated server, each stays on one core. `WithThreads(0)` therefore suits short and long texts alike.

int8 does not change the decisions on our references (92.6% accuracy in int8, 92.5% in float32 for the prompt-injection detector). Check it on your own model: `indecis eval` computes in int8 by default, and in float32 with `-int8=false`.

## Shrinking a model

The embedding table (256,000 tokens × 384 dimensions) holds 93% of the weights. `indecis compact` offers two reductions:

- **`-int8-embeddings`** stores the table in int8, with one scale per row. The file size is halved with no measured loss on our references, open mode included. Hugging Face tools cannot read this format.
- **`-corpus`** removes from the vocabulary the tokens that a representative corpus never uses. A text covered by the corpus is tokenized exactly as before; a word missing from the corpus is split into smaller pieces, which the model never saw in training.

Pruning is a decision to make knowingly:

| Model | Vocabulary | File | Measured effect |
| --- | --- | --- | --- |
| prompt-injection detector, pruned on its training data | 256,000 → 78,890 | 289 → 160 MB | none (AUC 0.972 → 0.970) |
| same model, pruned, with an int8 table | 78,890 | 58.5 MB | none |
| email classification in open mode, unforeseen texts | 256,000 → 119,480 | 260 → 160 MB | Enron 41.9 → 38.4%, ASN letters 23.8 → 18.4% |

Every `indecis compact` also writes a `tokenizer.bin` next to the `tokenizer.json`: the tables of the tokenizer as they sit in memory, mapped at load time instead of parsed (13.7 MB for 256,000 tokens, 4.4 MB for the pruned vocabulary). `indecis compact -model dir`, without `-corpus` or `-int8-embeddings`, writes only that file; from Go, `tokenizer.WriteBinary`. The file is used only if it was written from the `tokenizer.json` beside it (SHA-256 digest): a JSON changed afterwards is parsed again.

For a known domain, prune on the training data. For a model that will see unforeseen texts, keep the whole table and use `-int8-embeddings` only. Never put evaluation sets in the pruning corpus.

## What makes inference fast

- **A dedicated inference path**: nothing is kept for backpropagation, buffers are reused, and the weights are prepared once for the matrix products.
- **int8**: weights quantized per channel, activations per token, exact integer sums. The micro-kernel uses the AVX-VNNI `VPDPBUSD` instruction, in its VEX form that the Go assembler does not know: `linalg/gen_vnni.py` writes it byte by byte. A processor with AVX2 but no VNNI (AMD before Zen 4, Intel before Cascade Lake and Alder Lake) goes through `VPMADDUBSW` and `VPMADDWD` instead (`linalg/gen_avx2i8.py`). `VPMADDUBSW` saturates the sum of two uint8·int8 products, so the kernel first moves the sign of each activation onto the weights it multiplies, which bounds the sum: the integers are those of `VPDPBUSD`. The float results match the VNNI kernels bit for bit while the integer sums stay under 2²⁴, which real activations do; beyond, the two round differently in the last bit.
- **Go 1.27 portable SIMD** for everything around the products: quantization, rescaling, GELU, normalization, softmax. Each operation has a scalar fallback with the same contract, and none is written in assembly.
- **A memory-mapped embedding table**: only the pages of the tokens actually met are read.
- **Few passes around the products**, in AVX2 assembly where portable SIMD lacks registers: the activations are quantized in one pass (maximum, then rounding narrowed 32 values at a time), the gated GELU keeps its 17 constants in memory operands rather than spilling them, and the last rows of a product, when the text length is not a multiple of 6, are rescaled in the kernel too.
- **Lean loading**: the tokenizer is mapped from its `tokenizer.bin` (or streamed from its JSON) and shared between models with identical tokenizer files, and the layer matrices are quantized one at a time.

## Long texts

Attention is computed in blocks, with a softmax updated block after block: memory grows with the length, not with its square. The local layers (128-token window) only visit the blocks of their window.

| Tokens | a8m, one core | a8m, all cores | a25m, all cores |
| --- | --- | --- | --- |
| 256 | 25 ms | 24 ms | 75 ms |
| 1,024 | 149 ms | 82 ms | 268 ms |
| 4,096 | 1.4 s | 0.65 s | 1.9 s |

The global layers (one in three) stay quadratic in compute.

Reading further pays off in search, although the models were fine-tuned on 256 tokens. On long French Wikipedia articles (MLDR, 200 test questions against their 200 articles and 800 others, 5,000 words in the median), one embedding per article, int8, nDCG@10 by tokens read:

| Tokens read | 256 | 512 | 1,024 | 2,048 | 4,096 | 8,192 |
| --- | --- | --- | --- | --- | --- | --- |
| a8m | 0.742 | 0.741 | 0.743 | 0.758 | 0.809 | **0.839** |
| a25m | 0.758 | 0.749 | 0.757 | 0.781 | 0.827 | **0.851** |
| a25m fine-tuned for search | 0.763 | 0.759 | 0.758 | 0.784 | 0.836 | **0.863** |

Quality stays flat up to 1,024 tokens, then rises by about 10 points up to the model's limit of 8,192 tokens. The questions were written from one paragraph of their article: part of the gain may come from reading that paragraph rather than from understanding long texts better, which these numbers do not separate. Encoding the 1,000 articles at 8,192 tokens took about 10 minutes with a8m and 25 with a25m, on all cores, against under half a minute at 256.

## Server under load

Each request holds its own buffers, about 10 MB for 256 tokens. Memory therefore levels off according to the number of simultaneous requests, which `indecis-serve -max-concurrent` and `-memory-limit` bound. With two models served and 16 parallel clients: 394 MB at most with the default settings, 246 MB with `-max-concurrent 8 -memory-limit 256`, for 12% less throughput.

The server keeps the garbage about 64 MB above the live memory and returns what the requests leave once it has been idle for 10 seconds (`-memory-headroom`, `-memory-idle`, see [serving.md](serving.md)). With the compact bekko a25m embedding model, 8 requests of 64 passages of 512 tokens on 14 cores: 31 MB at rest, a peak of about 375 MB, and 36 MB again 15 seconds later. Without these two settings the same load peaked at 800 to 950 MB and stayed there.

Grouping simultaneous requests into batches (`WithBatching`, `indecis-serve -batching`) brings little on CPU: 3 to 8% more throughput on one-sentence requests, nothing on 256-token requests, and more memory. It is off by default.

`go run ./tools/infbench -model … -int8 -threads 0 -clients n` measures the throughput of n simultaneous clients, each sending one length of text, then all lengths in turn (15 to 256 tokens). On this mixed load, with 4 clients, throughput rises by 19% (604 to 719 requests/s) the latency of 89-token texts halves and that of 34-token texts drops by 29%, while 256-token texts take 15% longer (10.9 ms instead of 9.5): they no longer take every core. With 8 and 16 clients, throughput does not change; 89-token texts wait 22% less with 8 clients, 256-token texts 8 to 14% more.
