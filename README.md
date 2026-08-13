---
title: Saree Visual Similarity Search
emoji: 🥻
colorFrom: pink
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: AI agent that finds visually similar sarees from an image
---

# 🥻 Saree Visual Similarity Search

An AI agent that finds visually similar sarees from a photo or an image link. The
agent decides when a similarity search is being asked for, calls a typed search
tool, and returns ranked matches with per-channel similarity scores.

Visual similarity search over a real saree catalogue, built as a portfolio project.

[![CI](https://github.com/Iqbalmeerajohn/tailortalk-saree-visual-search/actions/workflows/ci.yml/badge.svg)](https://github.com/Iqbalmeerajohn/tailortalk-saree-visual-search/actions/workflows/ci.yml)
[![Live health check](https://github.com/Iqbalmeerajohn/tailortalk-saree-visual-search/actions/workflows/live-health-check.yml/badge.svg)](https://github.com/Iqbalmeerajohn/tailortalk-saree-visual-search/actions/workflows/live-health-check.yml)
[![Docker smoke test](https://github.com/Iqbalmeerajohn/tailortalk-saree-visual-search/actions/workflows/docker-smoke-test.yml/badge.svg)](https://github.com/Iqbalmeerajohn/tailortalk-saree-visual-search/actions/workflows/docker-smoke-test.yml)

| | |
|---|---|
| **Live app** | **https://saree-visual-similarity-search.streamlit.app** |
| **Repository** | https://github.com/Iqbalmeerajohn/tailortalk-saree-visual-search |
| **Corpus** | 1,059 catalogue images · 645 designs |
| **Embedding model** | `Marqo/marqo-fashionSigLIP` (fashion-domain SigLIP, ViT-B/16) |
| **Vector store** | FAISS `IndexFlatIP` — exact cosine |
| **Agent** | LangChain tool calling; provider set by env var (default **Gemini 3.5 Flash Lite**, free tier), deterministic fallback |
| **Frontend** | Streamlit |

---

## 60-second review path

1. Open the app. Go to the **Try a sample** tab and click any sample — this loads a
   catalogue image as the query, so you don't need a saree photo to hand.
2. Type **"find visually similar sarees"**. You get 8 ranked cards, each showing a
   calibrated similarity score plus a breakdown into colour / pattern / global.
3. Type **"same design but in blue"**. Watch the agent switch to
   `emphasis="pattern"` with `colour_filter="blue"` — open the
   **🔧 Tool call and raw output** expander below the results to see the exact
   JSON arguments the model produced.
4. Click **More like this** on any card to re-query from that item.
5. Try the **Image URL** tab with any saree image URL, and try pasting a *webpage*
   URL to see the error handling.
6. Ask **"what fabrics do you have?"** — the agent answers from catalogue facts
   without calling a tool.

---

## Contents

- [What the dataset actually is](#what-the-dataset-actually-is)
- [Architecture](#architecture)
- [Model choice](#model-choice)
- [Vector database choice](#vector-database-choice)
- [Agent and tool schema](#agent-and-tool-schema)
- [Preprocessing](#preprocessing)
- [What I did to improve search quality](#what-i-did-to-improve-search-quality)
- [Evaluation](#evaluation)
- [Setup](#setup)
- [Cloud deployment architecture](#cloud-deployment-architecture)
- [Deployment](#deployment)
- [Assumptions](#assumptions)
- [Trade-offs](#trade-offs)
- [Known limitations](#known-limitations)

---

## What the dataset actually is

The first finding changed the whole pipeline, so it goes first.

**The assignment's "Image Database" link is not a folder of images.** It resolves
to `byrappa_tejas_31july.csv` (254,879 bytes) — a product feed whose `image_url`
column points at the merchant CDN. The image bytes are not supplied, so acquiring
and validating the corpus is part of the pipeline rather than a given.

| Property | Value |
|---|---|
| Feed rows | 1,074 |
| Distinct image URLs | 1,074 (all `.webp`, all on `byrappasilk.in`) |
| Distinct SKUs | **655** — so SKU is not a primary key |
| Unreachable URLs | 4 (HTTP 404), listed in `data/dead_urls.csv` |
| Images indexed | 1,059 (11 further images were lost to a local memory failure during the build; see Known limitations) |
| Out of stock | 794 of 1,074 |
| Retail price range | ₹895 – ₹52,995 |
| Dimensions | 622–2989 × 1020–4096, median ≈ 991 × 1440, always portrait |
| Total download | 130.5 MB |

### The finding that shaped the evaluation

158 SKUs carry 2–11 images each. The obvious reading — multiple photographs of one
product — is wrong. Rendering the largest group (`AA213084`, 11 images) as a contact
sheet showed **the same design in eleven different colourways**, and 143 of the 158
multi-image SKUs have product names differing only by a colour word:

```
Linen Saree Pastel Mint Green With Ikkat Print Pallu  AA213084
Linen Saree Light Pink With Ikkat Print Pallu        AA213084
Linen Saree Deep Maroon                              AA213084
...
```

This makes same-SKU siblings **valid ground truth for design similarity and
actively wrong for colour similarity**. It is the basis of a fully automatic
evaluation with zero manual labelling — and it would have been a trap if used
naively, since optimising same-SKU recall alone rewards a model for *ignoring
colour*, the single most salient axis for a shopper. See [Evaluation](#evaluation).

### Two more properties that drove design decisions

**Backdrops are not uniform.** Sampling 250 images found 17 distinct coarse
backdrop colours: mostly flat light grey or off-white, but a substantial minority
are shot on warm styled sets with vases, arches and hanging drapes. A global
embedding on the raw frame partly ranks on props.

**Resolution vs. model input.** The median image is ~991 × 1440. A single 224 × 224
resize is a ~6× linear downsample, which destroys the zari border and weave detail
that actually distinguishes one saree from another. Tiling is therefore a
requirement, not an optimisation.

Regenerate all of the above with:

```bash
python scripts/00_dataset_report.py --probe 60
```

Output: [`eval/dataset_report.md`](eval/dataset_report.md).

---

## Architecture

Offline and online phases are strictly separated. The deployed app never touches
the merchant CDN and never embeds the corpus.

```
OFFLINE  (scripts/, run once; artifacts committed to the repo)

  byrappa_tejas_31july.csv
        │
        ├─ catalogue.py ─► clean rows; parse Name → {fabric, colour, technique, region}
        ├─ download.py  ─► 12-way concurrent fetch, retries, dead-URL log
        ├─ preprocess.py─► neutralise watermark ▸ flood-fill background ▸
        │                  largest-component garment box ▸ global crop + 5 tiles
        ├─ embedders.py ─► FashionSigLIP on 6 crops → 768-d each
        ├─ colour.py    ─► masked HSV histogram (128-d) + 5-colour palette
        └─ index.py     ─► global.faiss + tiles.npy + colour.npy +
                           metadata.parquet + thumbs/  (18 MB total)

ONLINE  (app.py)

  Streamlit ──┬── file upload
              ├── image URL
              └── "More like this" / sample buttons
        │
        ▼
  Agent (LangChain tool calling; ── decides: visual search? text search? just talk?
         Gemini by default)
        │
        ▼
  TOOL search_similar_sarees(image_source, top_k, emphasis, filters…)
        │
        ├─ same preprocess.py + embedders.py path as offline  ← identical code
        ├─ Stage 1: exact cosine over all 1,059 vectors (FAISS), then metadata filter
        ├─ Stage 2: rerank top 120 on semantic + tile + colour + attribute
        └─ Stage 3: per-SKU diversity cap, then score calibration
        │
        ▼
  Ranked cards: thumbnail · calibrated score · sub-scores · price · product link
  plus an expander showing the exact tool-call JSON
```

**Why the same preprocessing module on both sides.** The indexed images are studio
shots on a light backdrop; a reviewer's query may be a screenshot or a phone photo.
Query/index skew is the dominant real-world failure mode for this kind of
retrieval, so `src/preprocess.py` is the single place image geometry is decided and
both paths call it.

---

## Model choice

### Primary: `Marqo/marqo-fashionSigLIP`

A SigLIP ViT-B/16 (203M params, 768-d) fine-tuned on large-scale e-commerce
fashion data.

**Why this rather than generic CLIP.** On a corpus where every item is a saree, a
general-purpose CLIP spends its leading dimensions encoding *"this is a garment /
a saree / a product photo"* — information that is essentially constant across all
1,059 items and therefore contributes nothing to ranking. FashionSigLIP was trained
to separate garments *within* fashion categories against titles carrying fabric,
colour and pattern words — the same attribute vocabulary present in this feed's
`Name` column. Its embedding space is already organised along the axes we need.

**Practical fit.** ViT-B/16 encodes the global crop plus 5 tiles in ~2.4 s on 4 CPU
threads (measured warm, end to end through the app; the first query after boot is
~7 s while caches warm). A ViT-L/14 or so400m backbone would roughly triple that once the
6-crop multiplier applies — too slow for an interactive chat demo.

**The text tower comes free**, which pays for itself twice: it powers the
`search_catalogue_by_text` tool, and it drives zero-shot attribute tagging of query
images (see [quality](#what-i-did-to-improve-search-quality)) without a second model.

**Verification that the weights are real.** Image `00000` is a *pink* Banarasi
saree. Zero-shot text probes score `a pink saree` **+0.096** > `a green saree`
**+0.072** > `a black leather jacket` **−0.057**, `a laptop computer` **−0.035**.
The loader also asserts that all **314** checkpoint tensors matched the
architecture and refuses to serve a partially-initialised model.

### Rejected alternatives

| Option | Why not |
|---|---|
| OpenAI CLIP ViT-B/32 | Weakest fine-grained resolution; exactly the "loose, generic results" the brief warns about |
| OpenCLIP ViT-L/14 (laion2b) | Strong, but ~3× slower with 6 crops and still not fashion-domain |
| SigLIP so400m | Best generic quality, far too heavy for free CPU × 6 crops |
| `patrickjohncyh/fashion-clip` | Fashion-tuned but on an older CLIP backbone |
| **DINOv2 as a second channel** | Implemented behind `USE_DINOV2=0` but **left off**: it roughly doubles query latency, and the ablation did not justify that cost on this corpus. Deployment stability outranked a marginal gain |
| Fine-tuning our own encoder | 1,059 images and a one-day budget; not feasible and not needed |
| Captioning every image with a multimodal LLM, then text search | Slow, costly, and discards precisely the fine visual detail that matters |

### A note on the image transform

FashionSigLIP's published `preprocess_cfg` uses `resize_mode: "squash"` — a plain
224 × 224 resize with **no centre crop**. This matters: the CLIP-family default of
`Resize(shorter_side) + CenterCrop` would slice the top and bottom off a 2:3
portrait saree and throw away the pallu. The transform is constructed explicitly
from that config in `src/embedders.py` so it cannot silently change under a
dependency bump.

---

## Vector database choice

**FAISS `IndexFlatIP` over L2-normalised vectors — exact cosine similarity.**

At ~1,059 vectors this is not a compromise, it is the correct answer:

1. **Exact, not approximate.** A brute-force scan of 1,059 × 768 floats is
   sub-millisecond. Every ANN index (HNSW, IVF, PQ) trades recall for speed — so
   here it would sacrifice the axis actually being graded to solve a performance
   problem that does not exist. The search scans the *whole* corpus rather than a
   truncated top-k, which also means a metadata filter can never push a relevant
   item outside a pre-truncated candidate list.
2. **No API key, no network hop, no cold start.** The brief requires the app to
   work out of the box for a reviewer. A hosted vector DB adds a credential that
   can expire and a free tier that can idle-suspend mid-grading.
3. **Deploys as a committed file.** `global.faiss` is ~3 MB and lives in git, so
   the app boots with its index already present.

| Rejected | Why |
|---|---|
| Pinecone | External API key plus free-tier idle suspension — a live demo that can fail during grading, for no benefit at 1k vectors |
| Qdrant | Excellent, but needs a server or Cloud account; adds deployment surface the brief does not reward |
| ChromaDB | Its value is persistence + metadata filtering, which Parquet already provides at this scale |
| Raw NumPy matmul | Honestly sufficient here, but the brief explicitly asks for a vector store and FAISS costs nothing to adopt |

**Scaling note, so the choice reads as a decision and not a default:** at ~1M+
vectors, or with multi-tenant metadata filtering, I would move to Qdrant with HNSW.
`src/index.py` keeps a narrow `search` / `save` / `load` surface so that is a
single-file change.

### Index artifacts

| File | Contents | Purpose |
|---|---|---|
| `global.faiss` | 1,059 × 768 float32 | Stage-1 exact recall |
| `tiles.npy` | 1,059 × 5 × 768 float16 | Stage-2 fine-grained rerank |
| `colour.npy` | 1,059 × 148 float32 | Masked HSV histogram + palette |
| `metadata.parquet` | 1,059 rows | Filtering, display, evaluation |
| `thumbs/` | 1,059 × 256 px webp | Served by the UI — no CDN dependency |
| `build_info.json` | provenance | Model, tile layout, weights, calibration |

`tiles.npy` is float16 because it is the largest artifact and gets committed;
reranking is insensitive to that precision loss.

---

## Agent and tool schema

The brief's closing hint — *"the tool schema the LLM calls, and the quality of what
it returns, decide the outcome"* — is treated as the specification.

### Input schema (`search_similar_sarees`)

```python
image_source:   str   = "uploaded"          # or a direct http(s) image URL
top_k:          int   = 8                   # 1..24
emphasis:       Literal["balanced","colour","pattern","fabric"] = "balanced"
colour_filter:  str | None = None
fabric_filter:  str | None = None
max_price:      int | None = None
in_stock_only:  bool = False
```

### Output schema

```python
query_summary:        str
weights_used:         dict[str, float]      # the fusion weights actually applied
n_candidates_scored:  int
query_attributes:     list[str]             # zero-shot read of the query image
latency_ms:           int
note:                 str                   # machine-readable status
matches: [ { rank, sku, name,
             score,                          # calibrated 0-1
             semantic_score, tile_score, colour_score, attribute_score,
             matched_attributes, product_url, retail_price, in_stock } ]
```

### Three schema decisions worth calling out

**`emphasis` is a closed enum, not raw float weights.** An LLM reliably maps *"same
design but in blue"* onto `emphasis="pattern", colour_filter="blue"`, and is
unreliable at inventing calibrated floats. Keeping the model inside its competence
is worth more than the extra expressiveness. Humans who *do* want raw weights get
them in the sidebar's Advanced panel, which bypasses the enum.

**The output carries per-channel sub-scores.** This is what lets the assistant
explain *why* two sarees match ("same ikkat pallu, different shade") rather than
asserting a single opaque number, and it makes the ranking auditable by a reviewer.

**Filters are opt-in, and the field descriptions say so.** Over-constraining into an
empty result set is the classic tool-calling failure mode. `in_stock_only` in
particular carries a warning in its description that most of this catalogue is out
of stock, so the model does not silently hide 74% of the corpus.

Binary image data never passes through the LLM. The UI deposits the query image in
a `QueryContext` and the tool reads `image_source="uploaded"` to pick it up; URLs
are fetched inside the tool using the same validation as the offline downloader.

### Second tool

`search_catalogue_by_text(query, top_k, filters…)` handles *"purple organza under
₹5000"* with no image, using the shared image-text embedding space. Two tools
total — enough to demonstrate real routing, few enough to stay reliable.

### Control flow and provider independence

Tools are bound with LangChain's `bind_tools()` and driven by an explicit,
iteration-capped loop rather than a prebuilt agent executor. Three reasons:

- LangChain's high-level agent constructors have moved twice across recent major
  versions (`initialize_agent` → `create_tool_calling_agent` → v1 `create_agent`);
  `bind_tools` plus a loop is the stable surface underneath all of them.
- The loop is **provider-agnostic**. `bind_tools()` normalises tool declarations and
  every LangChain chat model exposes `.tool_calls` in the same shape, so one loop
  drives all three providers.
- It makes control flow auditable: the UI surfaces the exact tool call, iterations
  are capped, and a tool exception becomes a normal assistant reply.

**The runtime model is configuration, not code.** `src/agent/llm.py` holds a small
provider registry; the deployment picks one by environment variable:

```bash
LLM_PROVIDER=gemini            # gemini (default) | anthropic | openai
LLM_MODEL=gemini-3.5-flash-lite  # blank uses the provider default
GOOGLE_API_KEY=...             # or GEMINI_API_KEY
```

Default is **Google Gemini 3.5 Flash Lite**, chosen because its free tier supports
function calling without requiring billing to be enabled — the app is fully
demonstrable at zero cost. `openai` also covers any OpenAI-compatible endpoint via
`OPENAI_BASE_URL` (Groq, Together, OpenRouter, a local vLLM), which is the escape
hatch if a free tier changes terms. An unknown `LLM_PROVIDER` logs a warning and
falls back to the default rather than taking the app down, and integration packages
are imported lazily so a missing optional dependency degrades to the deterministic
fallback instead of breaking startup.

#### One portability detail that matters

Optional filter fields are declared as `str = ""` / `int = 0` rather than
`str | None = None`. A nullable field serialises to JSON Schema
`anyOf: [string, null]`, which Gemini's function-declaration converter rejects or
mishandles. Using a single primitive type with a sentinel default keeps the schema
valid across every provider. There is a test asserting no field is a nullable union,
and another asserting the schemas convert to Gemini function declarations with the
`emphasis` enum and all field descriptions intact
(`tests/test_llm_provider.py`) — verified offline, no API key needed.

### Degradation, because the app must never break

| Condition | Behaviour |
|---|---|
| No LLM API key | `FallbackAgent` routes deterministically — infers emphasis from keywords, still invokes the real tool through its real schema. Visual search fully works. |
| LLM constructor raises | Same fallback, logged, no traceback shown |
| Tool raises inside the loop | Error is serialised back to the model as a `ToolMessage`; the model apologises in prose |
| Iteration cap reached | Returns whatever the tools produced, with `error="max_iterations_reached"` |
| Agent layer raises entirely | App runs the search directly and says so |
| Bad URL / non-image / >10 MB | Friendly message naming the likely cause |

---

## Preprocessing

`src/preprocess.py`. Three transforms, each traceable to a measured dataset property.

**1. Watermark neutralisation.** A `BYRAPPASILKS` mark sits top-left on much of the
corpus and is absent from user queries — a systematic domain shift. The patch is
overwritten with the *estimated backdrop colour*, which guarantees the segmentation
below classifies it as background. (An earlier version pasted neighbouring pixels
and left a faint block that the mask then picked up as garment.)

**2. Garment isolation — and why it is not a threshold.** A naive
"pixel differs from backdrop colour" mask failed twice during development:

- White, cream and pastel sarees — the largest colour group in the feed — are close
  in RGB to the light studio backdrop, so their interiors were classified as
  background, punching holes through the mask and biasing the colour histogram
  away from exactly those items.
- Styled sets contain props and two-tone backdrops that a threshold happily
  includes in the garment box.

The implemented method instead:

1. estimates backdrop colour as the **median** of a thin border ring (robust to
   props intruding on the frame edge);
2. **flood-fills the background inward from the frame border** — interior
   light-coloured fabric is unreachable and therefore survives as garment;
3. keeps only the **connected component containing the frame centre** — a vase at
   the far left or an arch at the top is not connected to the centred garment, so
   it drops out;
4. falls back to a centred crop if the result is implausible (< 30% of width or
   < 42% of height).

Both failures are covered by regression tests
(`test_light_garment_interior_is_not_masked_away`,
`test_side_prop_is_excluded_from_the_garment_box`).

**3. Tiling.** Five fixed-layout tiles over the garment crop — upper drape, mid
body, lower body, pallu/hem, and the right-hand fall where the border usually sits.
A fixed layout rather than detected regions is deliberate: corpus composition is
highly consistent (garment centred, vertical, 67–99% of frame width), so fixed
fractions land on comparable garment parts at zero inference cost and with no
failure mode of their own.

Implemented with **NumPy and Pillow only** — no OpenCV, no scikit-learn — which
keeps the deployment image small and the build fast.

---

## What I did to improve search quality

The brief warns that a basic embedding search returns loose results here because
every image is the same garment type. Eight interventions, in rough order of
contribution:

**1. Garment isolation.** Removes props, podiums and styled backdrops from the
embedding, and normalises an arbitrary-background query photo toward the indexed
distribution. Described above.

**2. Tiled multi-crop embedding + Chamfer rerank.** The global crop plus 5 tiles are
embedded. Stage 1 uses the renormalised mean of the six vectors (one vector, fast
exact recall). Stage 2 scores a **tile-set to tile-set Chamfer similarity**: for
each query tile take its best-matching candidate tile, then average over query
tiles. Mean-of-max rather than a single global max — a lone strong tile pair is
often coincidence (two plain mid-body regions), whereas agreement across regions is
what actually indicates the same design.

**3. Masked colour descriptor.** An 8 × 4 × 4 HSV histogram plus a 5-colour k-means
palette, computed **only inside the garment mask**. The masking is the detail that
makes it work: over the whole frame, every item on the same grey studio backdrop
would score as colour-similar. Comparison blends histogram intersection (robust to
a shifted dominant hue) with a symmetric palette assignment distance (sharper on
the one or two shades that drive human judgement).

Colour needs its own explicit, weighted channel because vision-language encoders
are trained toward semantic invariance and systematically under-weight exact hue —
and this catalogue proves colour is an *independent* axis, since 158 SKUs are the
same design in different colourways.

**4. Zero-shot query attribute tagging.** The query image is tagged with
colour / fabric / technique labels using the model's **own text tower** — no second
model. Candidates sharing those attribute families get a small rerank bonus
(weight ≈ 0.08). Deliberately small: it is a tie-breaker for distinctions the pixels
cannot settle at this resolution (tussar vs. linen), not a primary signal. A label
is only accepted when it leads the runner-up by a margin, because a confidently
wrong tag is worse than no tag.

**5. Weighted score fusion** across the four channels, with presets selected by the
tool's `emphasis` enum and tuned by grid search (below).

**6. Per-SKU diversity cap.** Capped at 2 results per SKU by default. This is a
direct payoff from the colourway finding: without it, one query can return eight
near-identical variants of a single design and the page looks broken.

**7. Two-stage retrieval.** Exact scan over all 1,059 vectors, then the expensive
tile-Chamfer and colour-EMD scoring on the top 120 only. Keeps latency interactive
while the expensive scoring still decides the visible ranking.

**8. Score calibration.** Every item in the corpus is a saree, so raw cosine has a
high floor and reporting it directly would make everything read as "~85% similar".
Displayed scores are rescaled against the corpus's own background similarity
distribution, so the number answers *how similar relative to an arbitrary saree*.
The calibration constants are measured during evaluation and stored in
`build_info.json`.

---

## Evaluation

No manual relevance labelling. The catalogue supplies two independent ground-truth
signals, and they deliberately pull in opposite directions.

**Metric 1 — Design-family Recall@k.** 158 SKUs hold 2–11 images that are the same
design in different colourways. Query with one image of a group; check whether its
siblings return. This measures pattern/design retrieval largely independently of
colour — and therefore **penalises colour weighting**, so it must never be
optimised alone.

**Metric 2 — Attribute Precision@5.** Share of the top 5 sharing the query's
colour / fabric / technique family, parsed from product names. This is the
counterweight: Colour-P@5 rewards exactly what Design-Recall punishes.

**`composite`** = mean(Design R@10, Colour P@5, Fabric P@5) is the objective
actually optimised, precisely because neither metric is trustworthy alone.

**Metric 3 — Robustness (self-retrieval@1).** Each held-out image is perturbed to
imitate a reviewer's screenshot or phone photo — JPEG q55, downscale to 384 px,
±20% brightness, −25% saturation, 4° rotation, 88% crop, white background — and we
check the original still ranks first. This is the metric that justifies the
garment-isolation and tiling work.

**Metric 4 — Visual audit.** Query + top-5 contact sheets in
[`eval/grids/`](eval/grids/), for human inspection.

Metrics are computed **without** the per-SKU diversity cap, so a presentation
choice does not contaminate retrieval measurement.

### Ablation — 571 queries, no diversity cap

| Configuration | Design R@1 | Design R@10 | Colour P@5 | Fabric P@5 | Technique P@5 | Composite |
|---|---|---|---|---|---|---|
| random baseline | 0.004 | 0.037 | 0.134 | 0.133 | — | — |
| global semantic only | 0.585 | 0.911 | 0.530 | 0.708 | 0.489 | 0.669 |
| tiles only | 0.678 | 0.944 | 0.487 | 0.763 | 0.559 | 0.670 |
| colour only | 0.156 | 0.364 | 0.590 | 0.316 | 0.256 | 0.465 |
| semantic + tiles | 0.646 | 0.930 | 0.517 | 0.732 | 0.532 | 0.674 |
| semantic + tiles + colour | 0.613 | 0.890 | 0.560 | 0.686 | 0.475 | 0.674 |
| **all four (shipped `balanced`)** | **0.613** | **0.893** | **0.599** | **0.719** | **0.510** | **0.702** |
| grid-search optimum | 0.678 | 0.940 | 0.557 | 0.766 | 0.561 | 0.705 |

Every channel is far above chance (Design R@10 0.89 vs 0.037; Colour P@5 0.60 vs 0.134).

**Grid search confirms the reasoned weights.** The shipped `balanced` preset
(0.40 / 0.24 / 0.28 / 0.08) scores 0.702 against the grid-search optimum's 0.705 —
a 0.4% difference. I kept the hand-set weights: the optimum trades 0.042 of Colour
P@5 for design recall, and colour is the more visible axis to a shopper.

### The emphasis enum measurably works

| Preset | Design R@10 | Colour P@5 | Fabric P@5 | Technique P@5 |
|---|---|---|---|---|
| `balanced` | 0.893 | 0.599 | 0.719 | 0.510 |
| `colour` | 0.757 | **0.637** | 0.566 | 0.382 |
| `pattern` | **0.937** | 0.554 | 0.763 | 0.558 |
| `fabric` | 0.928 | 0.605 | **0.788** | **0.589** |

Each preset leads on the axis it names. This is a regression-tested property
(`test_colour_emphasis_improves_colour_agreement`), not a claim.

### Robustness to query shift — 30 images × 7 perturbations

| Perturbation | self-retrieval@1 | @5 |
|---|---|---|
| JPEG q55 | 1.000 | 1.000 |
| downscale to 384 px | 1.000 | 1.000 |
| brightness +20% | 1.000 | 1.000 |
| saturation −25% | 1.000 | 1.000 |
| rotate 4° | 1.000 | 1.000 |
| crop 88% | 1.000 | 1.000 |
| background replaced with white | 0.967 | 1.000 |
| **mean** | **0.995** | **1.000** |

A screenshot, a recompression, a crop or a re-shot background does not break
retrieval — which is the property the preprocessing work exists to buy.

### Two measurement problems I found and fixed

Both were discovered *because* the metrics existed, and both changed the shipped
system rather than just the report.

**1. Un-normalised fusion made the weights meaningless.** Measured within-query
standard deviations differ by an order of magnitude across channels — semantic
0.017, tile 0.019, colour 0.085, attribute 0.178. Since a channel's influence on
ranking is `weight × spread`, not `weight`, the nominal `balanced` weights actually
delivered semantic 13.7%, colour 48.0% and attribute 28.9%. The visible symptom was
that `emphasis="pattern"` ranked *more* by colour than `emphasis="colour"` did,
because the attribute channel carries colour tokens and had the widest spread of
all. **Fix:** z-score each channel within the candidate set before weighting
(`SareeSearcher._standardise`). The preset table above is the result; before the
fix, `colour` scored 0.589 Colour P@5 against `pattern`'s 0.663 — backwards.

**2. The composite objective was biased against colour.** It began as a flat mean
of Design R@10, Colour P@5 and Fabric P@5. But design recall and fabric precision
are both pattern/texture axes, and design recall *actively penalises* colour
matching — same-SKU siblings are the same design in different colourways. So 2/3 of
the objective rewarded ignoring colour, and grid search duly drove the colour weight
to 0.07. **Fix:** the objective is now 50% "same kind of saree" (mean of design
recall and fabric precision) and 50% "right colour", which is the split a shopper
actually cares about. The optimum moved to colour 0.12, and the shipped weights sit
at the optimum.

**A caveat I did not fix, because it cannot be fixed at this scale.** The attribute
channel is built from tokens parsed out of product names, and Colour P@5 / Fabric
P@5 are parsed from *the same names*. That channel therefore has direct access to
the metric's ground truth. It is held at a fixed 0.08 and **excluded from the grid
search**, and the ablation reports attribute-off rows so the uncontaminated signal
is visible. Treat the `fabric` preset's 0.788 Fabric P@5 as flattered — it carries
attribute weight 0.18.

Reproduce with:

```bash
python scripts/03_evaluate.py --tune --grids --robustness 30
```

Full output: [`eval/results.md`](eval/results.md) and `eval/metrics.json`.

---

## Setup

The committed index means **steps 1–2 are optional** — the app runs straight from
the repository.

```bash
git clone <repo-url> && cd <repo>
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

streamlit run app.py                               # runs against the committed index
```

To rebuild the index from the feed:

```bash
python scripts/01_download_images.py    # ~1,070 images, 130 MB, ~5 min
python scripts/02_build_index.py        # embed + index, ~50 min on 4 CPU threads
python scripts/03_evaluate.py --tune --grids --robustness 30
```

Optional environment (see `.env.example`) — the app works with none of it set:

| Variable | Effect |
|---|---|
| `GOOGLE_API_KEY` | Enables the conversational LLM agent (Gemini free tier) |
| `LLM_PROVIDER` | `gemini` (default), `anthropic`, or `openai` |
| `LLM_MODEL` | Override the model; blank uses the provider default |
| `TORCH_THREADS` | CPU threads (default 4) |
| `USE_DINOV2` | Enable the optional texture channel (slower) |

Tests:

```bash
python -m pytest tests/ -q
```

---

---

## Cloud deployment architecture

The production application does not depend on a developer laptop being online.
Source control, verification and hosting are three separate systems:

```
Developer laptop            (optional -- only needed to author changes)
      |
      v
GitHub                      source control
      |
      v
GitHub Actions              CI/CD and external verification
      |-- ci.yml                    repo hygiene + 85-test suite on every push/PR
      |-- live-health-check.yml     HTTP reachability + browser smoke test,
      |                             on push, on demand, and every 6 hours
      +-- docker-smoke-test.yml     builds and boots the container image
      |
      v
Streamlit Community Cloud   live application hosting (redeploys from `main`)
      |
      v
Public application          https://saree-visual-similarity-search.streamlit.app
```

**GitHub Actions is not the web host.** It runs tests and observes the deployment from
outside; hosting stays on Streamlit Community Cloud. Every workflow is finite and
bounded -- no long-lived job, no `while true`, no indefinite sleep -- and all of them
run on standard `ubuntu-latest` runners, which are free for public repositories.

### What each workflow actually proves

| Workflow | Triggers | Proves |
|---|---|---|
| **CI** | push to `main`, PR, manual | Every Python file parses; no secret-shaped literal, `.env` or `secrets.toml` is committed; the index artifacts exist and are self-consistent (thumbnail count matches `n_images`, score calibration present); all **85 tests** pass |
| **Live health check** | push to `main`, manual, every 6h | The public URL is reachable with cookies enabled and Streamlit's own `_stcore/health` returns `ok`; then a headless Chromium confirms the app reached a **usable** state |
| **Docker smoke test** | Dockerfile/requirements changes, manual, weekly | The committed `Dockerfile` builds, the container boots, and Streamlit serves on the declared port 7860 |

### Two design details worth knowing

**Health checking must be cookie-aware.** Community Cloud performs a session-cookie
handshake in front of every app, including public ones. A bare `curl -L` cannot carry
the cookie between hops, bounces through `share.streamlit.io/-/auth/app`, and reports
`303` — which looks exactly like an authentication wall and is not one. The same
anonymous request with a cookie jar returns `200`. `scripts/06_health_check.py` always
uses a session, and says so in its docstring so the mistake is not repeated.

**HTTP 200 is not enough to call the app healthy.** Streamlit renders client-side, so
the served HTML is a ~1.5 KB bootstrap shell containing no catalogue text — grepping
the response for "Saree" would fail on a perfectly healthy deployment. The browser
stage asserts the sidebar corpus line (`N images · N designs`), which is rendered only
after `load_index()` succeeds, so it distinguishes "a web server answered" from "the
app loaded its index". It matches on **shape rather than exact counts**, so
re-indexing the catalogue cannot turn the monitor red.

### Running the same checks locally

The workflows call committed scripts, not inline logic, so anything CI does can be
reproduced by hand:

```bash
pip install -r requirements.txt -r requirements-dev.txt
pytest tests/ -q                                    # the 85-test suite

pip install requests
python scripts/06_health_check.py                   # reachability + liveness

pip install playwright && playwright install --with-deps chromium
python scripts/07_smoke_live.py                     # app-usable smoke test
```

### Scheduled-workflow caveat

GitHub disables scheduled workflows in repositories with no commit activity for 60
days. If the 6-hourly health check goes quiet, re-enable it from the Actions tab.

## Deployment

**Live: https://saree-visual-similarity-search.streamlit.app**

Platform: **Streamlit Community Cloud**, free tier, zero cost. Python 3.13, deployed
from `main` / `app.py` of the public GitHub repository. `GOOGLE_API_KEY` and
`LLM_PROVIDER` are set as Community Cloud **secrets** — never committed;
`.streamlit/secrets.toml` is git-ignored and absent from the repo.

Four properties make this deploy cleanly:

1. **The index is never built at startup.** Downloading 1,070 images and embedding
   them takes ~50 minutes and would re-run on every cold start. It is precomputed
   and committed; the boot log shows `loaded 314 weight tensors` and nothing else.
2. **Thumbnails are committed** (1,059 × 256 px, 6.5 MB). The UI never hot-links
   `byrappasilk.in`, which has dead URLs and could rate-limit a shared host.
3. **CPU-only torch wheel** via the `--extra-index-url` line in
   `requirements.txt`. The default wheel pulls ~2.5 GB of CUDA libraries.
4. **Everything is pinned**, so an upstream release cannot break the demo.

### Measured latency on the live deployment

| Scenario | Measured |
|---|---|
| Page load, warm container | ~1.8 s |
| Search, warm | **1435 – 1660 ms** |
| Search, first query on a fresh container | 4676 ms |
| End-to-end incl. Gemini round trip, warm | ~2.5 – 5 s |
| Model load at container start | ~35 s, once per container (`@st.cache_resource`) |
| First-ever build (mostly installing torch) | ~6 min |

### Verified on the public URL

| Test | Result |
|---|---|
| Upload a saree photo | **PASS** — rank 1 at 100% was the uploaded item's own catalogue entry |
| Direct image URL | **PASS** — fetched from the merchant CDN server-side |
| "Find sarees similar to this image" | **PASS** — Gemini tool call, reply citing sub-scores |
| "Find the same design but blue" | **PASS** — `emphasis="pattern"`, `colour_filter="blue"`; all 8 results blue/teal |
| More like this | **PASS** — re-queries from the chosen item (see the bug below) |
| Invalid / non-image URL | **PASS** — friendly message, no traceback |
| Refresh and cold start | **PASS** — boots clean, index loads, no rebuild |
| Results / scores / product info / images | **PASS** — differentiated scores, per-channel sub-scores, price, stock, SKU, product link, thumbnails |
| SKU diversity cap | **PASS** — observed capping one SKU at 2 of 8 results |

### One bug found by testing the live app

"More like this" fired a new search but ran it against the **previous** query image.
`st.file_uploader` returns the same held file on every rerun, so the unconditional
assignment overwrote the catalogue item the click had just selected. The symptom was
subtle and only visible live: a new search ran and reported fresh latency, but the
query source still showed the uploaded filename and the scores were byte-identical to
the previous turn. Uploads are now applied only when their fingerprint changes, and
`tests/test_app_state.py` covers the rerun sequence. Fixed, redeployed, re-verified:
source becomes `catalogue item QS283092` and the score distribution changes.


### Public accessibility verified anonymously

App visibility is "public and searchable", and that was confirmed from outside the
owner's session rather than assumed: a **separate browser with no Streamlit login**
loaded the URL (no sign-in redirect), rendered `1059 images - 645 designs` with the
Gemini badge active, and completed a real search - 8 matches, scores
79/52/48/42/40/40/40/36, 1537 ms, with a Gemini reply citing colour similarity.

One measurement trap worth recording: `curl -L` **without a cookie jar** on the bare
URL returns `303 See Other` and appears to bounce to
`share.streamlit.io/-/auth/app`, which looks exactly like an auth wall. It is not one.
Community Cloud performs a session-cookie handshake in front of every app, including
public ones; a cookieless client cannot carry the cookie between hops and loops until
it exhausts redirects. With `-c/-b` the same anonymous request returns `200`. Verify
public reachability with a real browser profile or a cookie-enabled client, never with
bare `curl -L`.

### Redeploying, or deploying elsewhere

Community Cloud redeploys automatically on push to `main`. `DEPLOY.md` covers the
alternatives — the committed `Dockerfile` runs on any Docker host (Cloud Run, Fly,
Railway, a VPS) with port 7860 and the same two secrets. Note that **Hugging Face
Spaces is not viable at zero cost**: `create_repo` rejects `space_sdk="streamlit"`
outright (the SDK was retired) and returns `402 Payment Required` for both `docker`
and `gradio` on a free account — only `static` is free, and it cannot run torch.

Total committed size is 23 MB (18 MB index + thumbnails, 4.5 MB evaluation grids,
0.4 MB code) — no Git LFS needed. The 130 MB of raw catalogue images is git-ignored
and regenerable.

---

## Assumptions

1. The Drive CSV **is** the "image database", and fetching the referenced images
   from the merchant CDN is in scope. The brief says "process, embed and index this
   dataset yourself" while supplying only URLs.
2. The 4 unreachable URLs are excluded from the index rather than failing the
   build. They are listed in `data/dead_urls.csv` for transparency.
3. Multi-image SKUs are colourway variants of one design, not duplicates or repeat
   shots — verified visually and by name inspection.
4. **Out-of-stock items stay in the index.** 794 of 1,074 rows are out of stock;
   excluding them would leave ~280 images and gut the catalogue. Stock is an
   optional filter instead.
5. Price and stock are metadata and filters only, never similarity signals.
6. "Visually similar" is operationalised as colour + fabric/texture + pattern +
   overall design, following the brief's own wording.
7. Product names are trustworthy enough to serve as attribute labels. They are
   merchant-authored and occasionally misspelled ("Coffe Brown", "Pasmina"), which
   the vocabulary in `src/data/catalogue.py` handles explicitly.

---

## Trade-offs

| Decision | Gained | Given up |
|---|---|---|
| FAISS flat vs. hosted vector DB | Exactness, zero deploy risk, no credential | Would not scale past ~10⁵ vectors |
| ViT-B/16 vs. larger backbone | ~2.4 s warm CPU latency with 6 crops | Some headroom on fine-grained accuracy |
| DINOv2 channel left off | Halved latency, smaller memory footprint | A possible marginal quality gain |
| 6 crops per image | Fine-grained border/pallu discrimination | 6× embedding cost (~50 min index build) |
| Fixed tile layout vs. segmentation | Zero inference cost, no failure mode | Assumes the corpus's consistent composition |
| Committed thumbnails | App independent of the merchant CDN | ~18 MB of repository size |
| `emphasis` enum vs. float weights | Reliable LLM tool calls | Less expressive (mitigated by the sidebar) |
| Score calibration | Interpretable scores | Displayed number is relative, not absolute cosine |
| Metrics from catalogue structure | Zero labelling cost, fully reproducible | Proxy ground truth, not human judgement |
| No fine-tuning | Fits the time budget | Domain adaptation left on the table |

---

## Known limitations

- **No true garment segmentation.** The flood-fill + largest-component method is
  robust on this corpus but can over-include a podium the garment rests on, and
  will degrade on a query photo with a cluttered background touching the garment.
- **Proxy ground truth.** Design-family recall and attribute precision are derived
  from catalogue structure and merchant-written names, not human relevance
  judgements. They are honest and reproducible, but they are not the same thing.
- **No colour constancy.** A saree photographed under warm indoor light will score
  differently from the same saree on the studio backdrop; the colour channel has no
  illuminant correction.
- **Attribute tags are zero-shot** and therefore imperfect; this is why their
  rerank weight is small and a margin threshold is required.
- **Single-image queries only** — no multi-image or text+image composed queries.
- **CPU latency.** ~2.4 s per warm query on 4 CPU threads, dominated by six ViT
  forward passes; the first query after a cold start is ~7 s. A free-tier Space is
  slower still, and Streamlit sleeps idle Spaces, so the very first interaction a
  reviewer makes will include container wake-up.
- **11 catalogue images are missing from the index** (1,059 of the 1,070 that
  downloaded). The build machine ran out of memory partway through the embedding
  pass — an orphaned process from an earlier diagnostic was holding 1.3 GB — and
  those images were skipped. The build script is checkpointed and logs every skip,
  so `python scripts/02_build_index.py` on a machine with adequate memory produces
  the full 1,070. This is a build-environment artifact, not a pipeline defect.
- **The index is a snapshot.** Prices, stock and the catalogue itself will drift
  from the merchant site; `build_info.json` records when it was built.
- **The LLM agent needs a key.** Without one the app is fully functional but the
  conversational routing is keyword-based rather than model-driven. The default
  provider's free tier is rate-limited (Gemini free tier is on the order of 10
  requests/minute), so rapid-fire chatting can hit a quota error; the app reports
  it and the search itself is unaffected.

---

## Repository layout

```
app.py                     Streamlit entry point (HF Spaces app_file)
requirements.txt           Pinned, CPU-only torch
src/
  config.py                All tunables; provenance recorded in build_info.json
  preprocess.py            Watermark, garment isolation, tiling  (shared both sides)
  embedders.py             FashionSigLIP; streaming weight loader
  colour.py                Masked HSV histogram + palette, NumPy only
  index.py                 FAISS persistence + exact stage-1 search
  search.py                Two-stage retrieval, fusion, rerank, diversity
  data/catalogue.py        Feed parsing + attribute vocabulary
  data/download.py         Concurrent fetch + shared URL/image validation
  agent/tools.py           Typed tool schemas and implementations
  agent/agent.py           Provider-agnostic tool-calling loop + fallback
  agent/llm.py             Provider registry; model chosen by env var
scripts/
  00_dataset_report.py     Regenerates the dataset findings
  01_download_images.py    Fetches the corpus (resumable)
  02_build_index.py        Preprocess → embed → index (checkpointed)
  03_evaluate.py           Metrics, weight tuning, ablation, audit grids
index/                     Committed artifacts + thumbnails
eval/                      dataset_report.md, results.md, metrics.json, grids/
tests/                     79 tests: parsing, preprocessing, retrieval, tools, agent, providers
data/                      Source CSV + dead_urls.csv (raw images git-ignored)
```

---

## Licence

Code: MIT. Catalogue imagery and product data belong to ByrappaSilks and are used
here solely to complete this assignment.
