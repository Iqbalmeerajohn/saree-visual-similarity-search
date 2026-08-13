"""Stage 6: external health check for the deployed Streamlit application.

    python scripts/06_health_check.py [--url URL] [--deadline 600] [--settle 0]

Runs from anywhere with network access -- a GitHub Actions runner, a laptop, a cron
box. Depends on `requests` alone, deliberately: the health workflow must not install
torch to answer "is the site up".

Two checks, in order of strength:

1. The public URL returns 200 after following redirects, **with cookies enabled**.
2. `<url>/~/+/_stcore/health` returns `ok` -- Streamlit's own liveness endpoint,
   which only answers once the server is actually serving the app.

Why cookies are not optional
----------------------------
Streamlit Community Cloud performs a session-cookie handshake in front of every app,
including public ones. A cookieless client cannot carry the cookie between hops, so it
bounces `app -> share.streamlit.io/-/auth/app -> /-/login` until it exhausts redirects
and reports `303`. That looks exactly like an authentication wall and is not one: the
same anonymous request with a cookie jar returns `200`. This script was written after
that misdiagnosis, so it always uses a `requests.Session`.

What this script deliberately does NOT do
-----------------------------------------
It cannot verify application *content*. Streamlit renders client-side, so the served
HTML is a ~1.5 KB bootstrap shell containing no catalogue text at all -- grepping it
for "Saree" would always fail. Proving the app reached a usable state needs a real
browser; see `scripts/07_smoke_live.py`.

Exit codes: 0 healthy, 1 unhealthy within the deadline, 2 bad usage.
"""

from __future__ import annotations

import argparse
import sys
import time

DEFAULT_URL = "https://tailortalk-saree-visual-search.streamlit.app"

# A browser-like agent; some CDNs treat default library agents differently.
USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/122.0 Safari/537.36"
)


def log(message: str) -> None:
    print(f"[health] {message}", flush=True)


def check_once(session, base_url: str, timeout: int) -> tuple[bool, str]:
    """One full attempt. Returns (healthy, human-readable detail)."""
    try:
        page = session.get(base_url, timeout=timeout, allow_redirects=True)
    except Exception as exc:  # noqa: BLE001 - any transport error is just "not yet"
        return False, f"page request raised {type(exc).__name__}: {exc}"

    hops = len(page.history)
    if page.status_code != 200:
        return False, (
            f"page returned {page.status_code} after {hops} redirect(s); "
            f"final url {page.url}"
        )

    health_url = f"{base_url.rstrip('/')}/~/+/_stcore/health"
    try:
        health = session.get(health_url, timeout=timeout, allow_redirects=True)
    except Exception as exc:  # noqa: BLE001
        return False, f"health request raised {type(exc).__name__}: {exc}"

    body = (health.text or "").strip().lower()
    if health.status_code != 200 or body != "ok":
        return False, (
            f"health endpoint returned {health.status_code} body={body[:60]!r} "
            f"(page itself was 200 after {hops} redirect(s))"
        )

    return True, (
        f"page 200 after {hops} redirect(s), {len(page.content)} bytes; "
        f"_stcore/health=ok"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument(
        "--deadline", type=int, default=600,
        help="hard ceiling in seconds for the whole check (default 600). The script "
             "always returns within roughly this budget; it never waits forever.",
    )
    parser.add_argument(
        "--settle", type=int, default=0,
        help="seconds to wait before the first attempt, for use right after a push "
             "while Community Cloud is still redeploying (default 0).",
    )
    parser.add_argument("--timeout", type=int, default=45,
                        help="per-request timeout in seconds")
    parser.add_argument("--interval", type=int, default=15,
                        help="base seconds between attempts; grows to 60s")
    args = parser.parse_args(argv)

    if args.deadline <= 0:
        log("--deadline must be positive")
        return 2

    try:
        import requests
    except ImportError:
        log("FAIL: `requests` is not installed. pip install requests")
        return 2

    log(f"target   : {args.url}")
    log(f"deadline : {args.deadline}s   per-request timeout: {args.timeout}s")

    if args.settle:
        # Bounded, and never longer than the deadline itself.
        settle = min(args.settle, args.deadline)
        log(f"settling {settle}s before the first attempt (deployment may be in flight)")
        time.sleep(settle)

    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    started = time.monotonic()
    attempt = 0
    last_detail = "no attempt completed"

    # Bounded loop: exits on success, or when the deadline is exhausted. There is no
    # unbounded `while True` here by design -- this runs in CI.
    while True:
        elapsed = time.monotonic() - started
        if elapsed >= args.deadline:
            break

        attempt += 1
        healthy, detail = check_once(session, args.url, args.timeout)
        last_detail = detail
        stamp = f"{elapsed:6.1f}s attempt {attempt}"

        if healthy:
            log(f"{stamp}: HEALTHY - {detail}")
            log(f"PASS: deployment healthy after {elapsed:.1f}s and {attempt} attempt(s)")
            return 0

        log(f"{stamp}: not ready - {detail}")

        # Back off, but never sleep past the deadline.
        wait = min(args.interval * min(attempt, 4), 60)
        remaining = args.deadline - (time.monotonic() - started)
        if remaining <= 0:
            break
        sleep_for = min(wait, remaining)
        if sleep_for > 0:
            log(f"          retrying in {sleep_for:.0f}s")
            time.sleep(sleep_for)

    total = time.monotonic() - started
    log("")
    log(f"FAIL: not healthy within {args.deadline}s ({attempt} attempt(s), {total:.1f}s)")
    log(f"last observation: {last_detail}")
    log("")
    log("Diagnostics to try by hand:")
    log(f"  curl -sSL -c /tmp/j -b /tmp/j -o /dev/null -w '%{{http_code}}\\n' {args.url}")
    log(f"  curl -sSL -c /tmp/j -b /tmp/j {args.url.rstrip('/')}/~/+/_stcore/health")
    log("A bare `curl -L` WITHOUT -c/-b returns 303 even when the app is healthy.")
    log("Also check https://share.streamlit.io for a stopped or sleeping app.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
