def get_context(subject_id: str | None = None, clip_metadata: dict | None = None) -> dict:
    """
    STUB: not wired to real subject/session data yet.
    Returns the agreed shape now so FusionState's schema doesn't change
    later when this becomes real.
    """
    return {"time_of_day": None, "subject_age": None, "activity": None}
