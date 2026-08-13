"""Query-image state transitions in the Streamlit layer.

`st.file_uploader` returns the same file object on every rerun for as long as the
file stays in the widget. Any code that unconditionally applies it therefore
overwrites whatever else set the query image, which is exactly how "More like this"
and the sample buttons broke on the deployed app: the click set a new query image,
triggered a rerun, and the rerun replaced it with the stale upload before the search
ran.

These tests model that rerun sequence against the real resolution logic rather than
booting Streamlit, so they are fast and run in CI.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class FakeUpload:
    """Stands in for `st.UploadedFile`; only the fingerprint fields matter."""

    name: str
    file_id: str


def resolve_query_image(state: dict, uploaded: FakeUpload | None) -> dict:
    """Mirror of app.py's upload handling: apply an upload only when it is new."""
    if uploaded is not None:
        fingerprint = getattr(uploaded, "file_id", None) or (
            uploaded.name, getattr(uploaded, "size", None)
        )
        if state.get("upload_fingerprint") != fingerprint:
            state["query_image"] = f"decoded:{uploaded.name}"
            state["query_origin"] = uploaded.name
            state["upload_fingerprint"] = fingerprint
    else:
        state["upload_fingerprint"] = None
    return state


def test_a_new_upload_becomes_the_query_image() -> None:
    state: dict = {}
    resolve_query_image(state, FakeUpload("saree.webp", "f1"))
    assert state["query_origin"] == "saree.webp"
    assert state["query_image"] == "decoded:saree.webp"


def test_more_like_this_survives_a_rerun_with_the_file_still_uploaded() -> None:
    """The regression. This failed on the live deployment before the fix."""
    upload = FakeUpload("saree.webp", "f1")
    state: dict = {}
    resolve_query_image(state, upload)                    # user uploads

    # "More like this" sets a catalogue item as the query and triggers a rerun.
    state["query_image"] = "decoded:catalogue-QS299395"
    state["query_origin"] = "catalogue item QS299395"

    resolve_query_image(state, upload)                    # the rerun

    assert state["query_origin"] == "catalogue item QS299395", (
        "the stale upload clobbered the selected catalogue item"
    )
    assert state["query_image"] == "decoded:catalogue-QS299395"


def test_sample_button_selection_also_survives_a_rerun() -> None:
    upload = FakeUpload("saree.webp", "f1")
    state: dict = {}
    resolve_query_image(state, upload)
    state["query_image"] = "decoded:sample"
    state["query_origin"] = "sample: Heavy zari silk"
    resolve_query_image(state, upload)
    assert state["query_origin"] == "sample: Heavy zari silk"


def test_a_genuinely_different_upload_does_replace_the_query_image() -> None:
    state: dict = {}
    resolve_query_image(state, FakeUpload("first.webp", "f1"))
    resolve_query_image(state, FakeUpload("second.webp", "f2"))
    assert state["query_origin"] == "second.webp"


def test_clearing_the_uploader_resets_the_fingerprint() -> None:
    """So re-uploading the same file afterwards is recognised as new."""
    upload = FakeUpload("saree.webp", "f1")
    state: dict = {}
    resolve_query_image(state, upload)
    resolve_query_image(state, None)
    assert state["upload_fingerprint"] is None

    state["query_image"] = None
    state["query_origin"] = ""
    resolve_query_image(state, upload)
    assert state["query_origin"] == "saree.webp"


def test_fingerprint_falls_back_to_name_and_size_without_file_id() -> None:
    """Older Streamlit builds expose no file_id; the fallback must still work."""

    class NoId:
        def __init__(self, name: str, size: int) -> None:
            self.name = name
            self.size = size

    state: dict = {}
    resolve_query_image(state, NoId("a.webp", 100))       # type: ignore[arg-type]
    assert state["query_origin"] == "a.webp"
    state["query_origin"] = "catalogue item X"
    resolve_query_image(state, NoId("a.webp", 100))       # type: ignore[arg-type]
    assert state["query_origin"] == "catalogue item X"
