"""A failed engine construction closes the routing trace it opened."""

import threading

import pytest


def test_a_failed_construction_closes_the_trace_file_and_its_writer(
    requires_mlx_any, tmp_path, monkeypatch
):
    from jitengine_qwen3_6_35b_a3b_m5.engine.engine import Engine
    from jitengine_qwen3_6_35b_a3b_m5.moe import residency

    opened = []

    class Recorded(residency.TraceWriter):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            opened.append(self)

    monkeypatch.setattr(residency, "TraceWriter", Recorded)
    model = tmp_path / "not-a-checkpoint"  # no config.json: init_checkpoint raises
    model.mkdir()
    path = tmp_path / "routing.trace"
    with pytest.raises(Exception):  # noqa: B017  whatever the checkpoint loader raises
        Engine(str(model), routing_trace=str(path))
    assert len(opened) == 1, "the trace opens before the checkpoint is read"
    (w,) = opened
    assert w.closed and w._f.closed
    w._writer.join(5)
    assert not w._writer.is_alive()
    assert not any(t.name == "routing-trace" and t.is_alive() for t in threading.enumerate())
    assert path.exists()  # a closed (empty) trace, not a leaked open one
