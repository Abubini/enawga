"""Markers the pipeline writes into stored answers so analytics can tell what really happened."""

# The model starts a reply with this when the documents did NOT contain the answer. It is removed before the user
# sees the reply, but kept at the start of the stored answer so the dashboard can list real knowledge gaps.
NO_ANSWER_MARKER = "[[NO_ANSWER]]"


def clean_answer(text: str | None) -> str:
    """A stored answer without the internal marker (for showing in the dashboard)."""
    text = text or ""
    return text[len(NO_ANSWER_MARKER):].lstrip() if text.startswith(NO_ANSWER_MARKER) else text


def is_unanswered(text: str | None) -> bool:
    return bool(text) and text.startswith(NO_ANSWER_MARKER)