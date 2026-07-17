from engagement_pipeline.context.context_provider import get_context


def test_get_context_returns_fixed_shape():
    ctx = get_context()
    assert ctx == {"time_of_day": None, "subject_age": None, "activity": None}


def test_get_context_ignores_arguments():
    ctx = get_context(subject_id="S001", clip_metadata={"clip": "abc"})
    assert ctx == {"time_of_day": None, "subject_age": None, "activity": None}


def test_context_keys_never_change():
    ctx = get_context(None, None)
    assert set(ctx.keys()) == {"time_of_day", "subject_age", "activity"}
