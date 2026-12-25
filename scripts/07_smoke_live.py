"""Stage 7: browser smoke test proving the deployed app reached a *usable* state.

    python scripts/07_smoke_live.py [--url URL] [--deadline 300]

    # one-time local setup
    pip install playwright && playwright install --with-deps chromium

Why a browser is required rather than curl
------------------------------------------
Streamlit renders client-side. The served HTML is a ~1.5 KB bootstrap shell whose only
recognisable strings are generic Streamlit ones -- it contains no catalogue text at
all, so grepping the response body for "Saree" would fail even on a perfectly healthy
deployment. `scripts/06_health_check.py` covers reachability and Streamlit's own
liveness endpoint over plain HTTP; proving the *application* is usable needs JS
executed, and that means a real browser.

What counts as "usable"
-----------------------
The sidebar corpus line (`N images - N designs`) is the load-bearing assertion. It is
rendered from `build_info.json` only after `load_index()` has succeeded, so its
presence proves the committed FAISS index and metadata were found and parsed -- not
merely that a web server answered. It is matched as a **regex on shape, not on exact
counts**, so re-indexing the catalogue cannot break this test.

A note on markers: assert only text the application actually renders. Product or
repository names that appear solely in documentation must never be asserted here --
doing so produces a permanently red check for a perfectly healthy deployment.

Content is searched across all frames, because Community Cloud serves the app inside
an iframe on the public URL.

Exit codes: 0 usable, 1 not usable within the deadline, 2 bad usage or missing
Playwright. On failure, a screenshot and the observed page text are written to the
diagnostics directory for upload as CI artifacts.
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

DEFAULT_URL = "https://saree-visual-similarity-search.streamlit.app"

# (label, compiled pattern, required)
MARKERS: list[tuple[str, re.Pattern[str], bool]] = [
    # Application identity -- the page H1.
    ("app title", re.compile(r"Saree Visual Similarity Search", re.I), True),
    # Usable state: only rendered after the committed index loads. Shape, not counts.
    ("corpus images", re.compile(r"\d[\d,]*\s+images", re.I), True),
    ("corpus designs", re.compile(r"\d[\d,]*\s+designs", re.I), True),
    # Interactive surface is present.
    ("query input affordance", re.compile(r"Try a sample|Drag and drop|Image URL", re.I), True),
    # Informational: helpful in logs, never fails the run.
    ("embedding model", re.compile(r"marqo|fashionSigLIP", re.I), False),
    ("vector store", re.compile(r"IndexFlatIP|faiss", re.I), False),
    ("llm agent badge", re.compile(r"LLM agent active|deterministic", re.I), False),
]


WAKE_BUTTON = re.compile(r"get this app back up", re.IGNORECASE)


def log(message: str) -> None:
    print(f"[smoke] {message}", flush=True)


def collect_text(page) -> str:
    """Visible text from every frame, so iframe-hosted content is included."""
    chunks: list[str] = []
    for frame in page.frames:
        try:
            chunks.append(frame.inner_text("body"))
        except Exception:  # noqa: BLE001 - frame may be detached or still loading
            continue
    return "\n".join(chunks)


def wake(page) -> None:
    """Press Community Cloud's wake-up button when the app has gone to sleep."""
    for frame in page.frames:
        button = frame.get_by_role("button", name=WAKE_BUTTON)
        if button.count():
            log("app is asleep: waking it")
            button.first.click()
            return


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--deadline", type=int, default=300,
                        help="hard ceiling in seconds for the whole check (default 300)")
    parser.add_argument("--diagnostics-dir", default="smoke-diagnostics")
    args = parser.parse_args(argv)

    if args.deadline <= 0:
        log("--deadline must be positive")
        return 2

    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        log("FAIL: playwright is not installed.")
        log("  pip install playwright && playwright install --with-deps chromium")
        return 2

    diagnostics = Path(args.diagnostics_dir)
    diagnostics.mkdir(parents=True, exist_ok=True)

    log(f"target   : {args.url}")
    log(f"deadline : {args.deadline}s")

    started = time.monotonic()
    observed = ""
    missing: list[str] = ["(no attempt completed)"]

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(args=["--disable-dev-shm-usage"])
        context = browser.new_context(viewport={"width": 1280, "height": 900})
        page = context.new_page()
        console_errors: list[str] = []
        page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)

        try:
            remaining = args.deadline - (time.monotonic() - started)
            page.goto(args.url, timeout=max(remaining, 30) * 1000, wait_until="domcontentloaded")
            log(f"loaded {page.url}")

            attempt = 0
            # Bounded polling: Community Cloud may be waking the container, and the
            # app then needs ~35s to load model weights before the sidebar renders.
            while time.monotonic() - started < args.deadline:
                attempt += 1
                observed = collect_text(page)
                missing = [
                    label for label, pattern, required in MARKERS
                    if required and not pattern.search(observed)
                ]
                elapsed = time.monotonic() - started

                if not missing:
                    log(f"{elapsed:6.1f}s attempt {attempt}: all required markers present")
                    for label, pattern, required in MARKERS:
                        hit = pattern.search(observed)
                        tag = "required" if required else "optional"
                        state = f"OK   {hit.group(0)[:48]!r}" if hit else "absent"
                        log(f"    [{tag}] {label:24} {state}")
                    shot = diagnostics / "healthy.png"
                    page.screenshot(path=str(shot), full_page=False)
                    log(f"screenshot: {shot}")
                    log(f"PASS: application usable after {elapsed:.1f}s")
                    return 0

                wake(page)
                log(f"{elapsed:6.1f}s attempt {attempt}: waiting on {missing} "
                    f"({len(observed)} chars of text so far)")
                slept = min(5, max(args.deadline - (time.monotonic() - started), 0))
                if slept <= 0:
                    break
                page.wait_for_timeout(slept * 1000)

            # Deadline exhausted -- capture everything useful before giving up.
            elapsed = time.monotonic() - started
            log("")
            log(f"FAIL: required markers still missing after {elapsed:.1f}s: {missing}")
            (diagnostics / "page-text.txt").write_text(observed or "(empty)", encoding="utf-8")
            page.screenshot(path=str(diagnostics / "failure.png"), full_page=True)
            (diagnostics / "final-url.txt").write_text(page.url, encoding="utf-8")
            if console_errors:
                (diagnostics / "console-errors.txt").write_text(
                    "\n".join(console_errors[:80]), encoding="utf-8")
                log(f"captured {len(console_errors)} console error(s)")
            log(f"diagnostics written to {diagnostics}/ "
                "(page-text.txt, failure.png, final-url.txt)")
            log("")
            log("Most likely causes, in order:")
            log("  1. app asleep or still waking -- rerun, or raise --deadline")
            log("  2. app crashed on boot -- check logs at https://share.streamlit.io")
            log("  3. committed index missing/corrupt -- the corpus line never renders")
            return 1
        finally:
            context.close()
            browser.close()


if __name__ == "__main__":
    sys.exit(main())
