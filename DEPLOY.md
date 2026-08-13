# Deployment

Target: **Hugging Face Spaces, Streamlit SDK, free CPU tier.** The YAML front matter
at the top of `README.md` is the Space configuration — Spaces reads it directly, so
there is no separate config file to maintain.

Chosen over Streamlit Community Cloud because that tier's ~1 GB memory ceiling will
not comfortably hold torch plus a 203M-parameter ViT (the model alone is ~1.2 GB
resident), and over Render because its free tier cold-starts slowly and sleeps.

---

## Why this deploys cleanly

| | |
|---|---|
| Index built at startup? | **No.** Precomputed and committed. Building takes ~50 min and would re-run on every cold start. |
| Images hot-linked from the merchant CDN? | **No.** 1,059 thumbnails are committed. The feed has dead URLs and a shared host IP could be rate-limited. |
| Repository size | 23 MB — no Git LFS needed |
| torch wheel | CPU-only, via the `--extra-index-url` line in `requirements.txt`. The default wheel pulls ~2.5 GB of CUDA libraries. |
| Dependencies | fully pinned, so an upstream release cannot break the demo |
| Works without an API key? | **Yes.** Falls back to deterministic tool routing; visual search is fully functional. |

---

## 1. Create the Space

Either through the web UI at <https://huggingface.co/new-space>:

- **Space name**: `saree-visual-search`
- **License**: MIT
- **SDK**: Streamlit
- **Hardware**: CPU basic (free)
- **Visibility**: Public

…or with the CLI:

```bash
pip install -U "huggingface_hub[cli]"
hf auth login
hf repo create saree-visual-search --repo-type space --space_sdk streamlit
```

## 2. Push the repository

```bash
git remote add space https://huggingface.co/spaces/<your-username>/saree-visual-search
git push space main
```

If the remote already has a commit, rebase onto it rather than force-pushing:

```bash
git pull --rebase space main && git push space main
```

The first build takes roughly 5–10 minutes, most of it installing torch.

## 3. Set the API key as a Space secret

Space **Settings → Variables and secrets → New secret**:

| Name | Value | Required |
|---|---|---|
| `GOOGLE_API_KEY` | a Gemini API key from <https://aistudio.google.com/apikey> | No — without it the app uses deterministic routing |
| `LLM_PROVIDER` | `gemini` (default), `anthropic`, or `openai` | No |
| `LLM_MODEL` | e.g. `gemini-3.5-flash` to override the default (`gemini-3.5-flash-lite`) | No |

Use a **secret**, not a variable, for the key — variables are visible in the build
logs.

Switching provider needs no code change. To use Anthropic or an OpenAI-compatible
endpoint instead, uncomment the corresponding line in `requirements.txt`, set
`LLM_PROVIDER`, and add that provider's key.

## 4. Verify the deployment

Work through the **60-second review path** in `README.md`. In particular:

1. The sidebar should report `1059 images · 645 designs` and the build timestamp.
2. The sidebar LLM badge should read `🟢 LLM agent active — gemini:gemini-3.5-flash-lite`
   (or your `LLM_MODEL`) if the secret took effect, or the amber
   deterministic-routing note if not.
3. Run a sample query. Expect 8 cards with **differentiated** similarity scores
   (roughly 35–80%), not all reading 100%.
4. Open the **🔧 Tool call and raw output** expander and confirm the tool arguments
   the model produced.

Expect the first query after a cold start to take ~10–20 s on free-tier hardware
(container wake-up plus model load); subsequent queries settle to a few seconds.

---

## Notes and gotchas

- **Free-tier rate limits.** Gemini's free tier is on the order of 10 requests per
  minute. Rapid-fire chatting can return a quota error; the app surfaces it and the
  search itself is unaffected.
- **Spaces sleep when idle.** The first visit after a period of inactivity includes
  container start-up. This is expected on the free tier.
- **`HF_TOKEN` is optional but helps.** Setting it as a Space secret raises the
  Hugging Face Hub download rate limit while the model checkpoint is fetched on first
  boot, which can make the very first cold start more reliable.
- **Do not commit `.env`.** It is git-ignored. Use Space secrets.
- **Memory.** The model is held in a `@st.cache_resource` singleton, so it loads once
  per container rather than per session or per rerun. Peak resident memory is roughly
  1.3 GB, which fits the free tier's 16 GB.

---

---

## Continuous integration and external monitoring

Verification runs on GitHub Actions, not on a developer machine. Three bounded
workflows, all on standard `ubuntu-latest` runners (free for public repositories):

| Workflow | Triggers | Typical duration |
|---|---|---|
| [`ci.yml`](.github/workflows/ci.yml) | push to `main`, pull requests, manual | ~1 min hygiene + ~2.5 min tests |
| [`live-health-check.yml`](.github/workflows/live-health-check.yml) | push to `main`, manual, every 6 hours | ~2 min |
| [`docker-smoke-test.yml`](.github/workflows/docker-smoke-test.yml) | build-input changes, manual, weekly | ~2.5 min |

**GitHub Actions does not host the application.** It runs the test suite and observes
the deployed app from outside. Hosting remains Streamlit Community Cloud.

### Deployment flow

Community Cloud redeploys automatically from `main`, so there is no bespoke deployment
step to maintain:

```
push to main -> GitHub Actions CI (tests)
             -> Community Cloud rebuilds and restarts the app   (asynchronous)
             -> live-health-check waits out the redeploy, then verifies the public URL
```

Because the redeploy is asynchronous, the health workflow does not assume the new build
is live the instant GitHub accepts the commit. On a `push` event it waits a bounded
settle period and then retries within a 600-second ceiling, so a green run means the
public URL was actually reachable and usable — not merely that the push succeeded.

What it does **not** verify is *which commit* is serving: Community Cloud exposes no
build identifier to the running app, so version confirmation would need a marker
committed on every push. That was judged not worth the churn, and is stated here rather
than implied.

### Reproducing the checks locally

Both checkers are committed scripts rather than inline YAML, so nothing CI does is
invisible:

```bash
pip install -r requirements.txt -r requirements-dev.txt
pytest tests/ -q                        # 85 tests

pip install requests
python scripts/06_health_check.py       # reachability + Streamlit liveness

pip install playwright && playwright install --with-deps chromium
python scripts/07_smoke_live.py         # confirms the app reached a usable state
```

### Secrets

The health workflows need **no secrets at all** — the app is public and neither stage
authenticates. CI deliberately runs with no LLM API key so the suite stays
deterministic and offline: the agent's tool-calling loop is driven by a stub LLM, and
the provider layer is asserted without a network call. The only place a real credential
lives is the Community Cloud secret store, where `GOOGLE_API_KEY` powers the deployed
agent.

## Rebuilding the index from scratch

Not needed to deploy — the artifacts are committed — but fully reproducible:

```bash
python scripts/00_dataset_report.py --probe 60   # dataset findings
python scripts/01_download_images.py             # ~1,070 images, 130 MB, ~5 min
python scripts/02_build_index.py                 # embed + index, ~50 min on 4 threads
python scripts/03_evaluate.py --tune --grids --robustness 30
python -m pytest tests/ -q                       # 79 tests
```

`scripts/02_build_index.py` is checkpointed and resumable, and logs every image it
skips. `scripts/03_evaluate.py` writes the score calibration back into
`index/build_info.json`, which the app reads — so if you retune the fusion weights,
re-run the evaluation or displayed scores will be mis-scaled.
