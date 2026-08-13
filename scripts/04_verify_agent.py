"""Stage 4: verify the real end-to-end LLM tool-calling path against a live provider.

Exercises the eight steps the agent must complete, and the four routing cases that
matter:

    1. user asks for visually similar sarees
    2. the model understands the request
    3. it emits the correct tool call
    4. the tool receives valid arguments
    5. the retrieval pipeline executes
    6. structured results return
    7. the model receives the tool result
    8. the model produces a final conversational reply

    python scripts/04_verify_agent.py

Requires a provider API key (see .env.example). Exits non-zero if the live path
fails, so this doubles as a pre-deployment gate.

Every line of output is passed through a redactor that removes any configured
credential, so a provider error message quoting the key cannot leak it into a log.
"""

from __future__ import annotations

import logging
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config  # noqa: E402  (imports load .env)
from src.agent.agent import FallbackAgent, SareeAgent  # noqa: E402
from src.agent.llm import llm_available, provider_label  # noqa: E402
from src.agent.tools import QueryContext, SareeTools  # noqa: E402
from src.index import load_index  # noqa: E402
from src.search import SareeSearcher  # noqa: E402

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
for noisy in ("open_clip", "httpx", "httpcore", "urllib3", "huggingface_hub", "PIL",
              "google", "google_genai", "langchain_google_genai"):
    logging.getLogger(noisy).setLevel(logging.ERROR)


def _secrets() -> list[str]:
    """Credential values that must never reach stdout."""
    names = ("GOOGLE_API_KEY", "GEMINI_API_KEY", "ANTHROPIC_API_KEY",
             "OPENAI_API_KEY", "HF_TOKEN", "HUGGINGFACE_TOKEN")
    return [v for v in (os.getenv(n, "") for n in names) if len(v) > 8]


def say(*parts: object) -> None:
    """Print with every known credential redacted."""
    text = " ".join(str(p) for p in parts)
    for secret in _secrets():
        text = text.replace(secret, "***REDACTED***")
    print(text, flush=True)


CASES = [
    {
        "name": "A. plain visual similarity",
        "message": "Find sarees similar to this image.",
        "with_image": True,
        "expect_tool": "search_similar_sarees",
        "expect": {},
    },
    {
        "name": "B. same design, different colour",
        "message": "Show me something with the same design but blue.",
        "with_image": True,
        "expect_tool": "search_similar_sarees",
        "expect": {"emphasis": "pattern", "colour_filter": "blue"},
    },
    {
        "name": "C. fabric emphasis",
        "message": "Find a similar fabric.",
        "with_image": True,
        "expect_tool": "search_similar_sarees",
        "expect": {"emphasis": "fabric"},
    },
    {
        "name": "D. non-search question (must NOT call a tool)",
        "message": "What fabrics do you have in the catalogue?",
        "with_image": False,
        "expect_tool": None,
        "expect": {},
    },
]


def main() -> int:
    say("provider:", provider_label() if llm_available() else "NO KEY CONFIGURED")
    if not llm_available():
        say("\nFAIL: no API key for the configured provider. Nothing to verify.")
        return 2

    searcher = SareeSearcher(load_index())
    query_id = str(searcher.index.metadata.iloc[0]["image_id"])
    query_image = searcher.get_catalogue_image(query_id)
    say(f"index: {len(searcher.index)} images; query image {query_id}")
    say(f"query product: {searcher.index.metadata.iloc[0]['name']}\n")

    results: list[tuple[str, bool, str]] = []

    for case in CASES:
        say("=" * 72)
        say(case["name"])
        say(f"  user: {case['message']!r}   (image attached: {case['with_image']})")

        context = QueryContext()
        if case["with_image"]:
            context.set(query_image, "verification")
        tools = SareeTools(searcher, context)

        try:
            agent: object = SareeAgent(tools, context)
        except Exception as exc:  # noqa: BLE001
            say(f"  CONSTRUCTION FAILED: {type(exc).__name__}: {exc}")
            results.append((case["name"], False, "agent construction failed"))
            continue

        started = time.time()
        try:
            reply = agent.run(case["message"])           # type: ignore[attr-defined]
        except Exception as exc:  # noqa: BLE001
            say(f"  LIVE CALL FAILED: {type(exc).__name__}: {exc}")
            results.append((case["name"], False, f"{type(exc).__name__}"))
            continue
        elapsed = time.time() - started

        called = [c["tool"] for c in reply.tool_calls]
        say(f"  tool calls: {called or '(none)'}")
        if reply.tool_calls:
            say(f"  arguments : {reply.tool_calls[-1]['args']}")
        say(f"  reply     : {reply.text[:220]}")
        say(f"  elapsed   : {elapsed:.1f}s")

        ok = True
        problems: list[str] = []

        if case["expect_tool"] is None:
            if called:
                ok, _ = False, problems.append(f"called {called} but should not have")
            if not reply.text.strip():
                ok, _ = False, problems.append("no conversational answer")
        else:
            if case["expect_tool"] not in called:
                ok, _ = False, problems.append(f"did not call {case['expect_tool']}")
            else:
                args = reply.tool_calls[-1]["args"]
                for key, want in case["expect"].items():
                    got = str(args.get(key, "")).lower()
                    if want not in got:
                        ok = False
                        problems.append(f"{key}={got!r} (wanted {want!r})")
                if reply.search_result is None or not reply.search_result.matches:
                    ok, _ = False, problems.append("tool returned no matches")
                if not reply.text.strip():
                    ok, _ = False, problems.append("no final conversational reply")

        if ok and reply.search_result is not None and reply.search_result.matches:
            top = reply.search_result.matches[0]
            say(f"  top match : #{top.rank} {top.score:.0%} {top.name[:56]}")

        say(f"  -> {'PASS' if ok else 'FAIL: ' + '; '.join(problems)}\n")
        results.append((case["name"], ok, "; ".join(problems)))

        time.sleep(4)   # free tiers are rate limited; be a good citizen

    say("=" * 72)
    say("SUMMARY")
    for name, ok, problem in results:
        say(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  ({problem})" if problem else ""))

    passed = sum(1 for _, ok, _ in results if ok)
    say(f"\n{passed}/{len(results)} routing cases passed")

    # The fallback must remain operational regardless of provider state.
    context = QueryContext()
    context.set(query_image, "verification")
    fallback_tools = SareeTools(searcher, context)
    fallback = FallbackAgent(fallback_tools, context).run("find similar sarees")
    fallback_ok = bool(fallback.search_result and fallback.search_result.matches)
    say(f"deterministic fallback still works: {fallback_ok}")

    return 0 if passed == len(results) and fallback_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
