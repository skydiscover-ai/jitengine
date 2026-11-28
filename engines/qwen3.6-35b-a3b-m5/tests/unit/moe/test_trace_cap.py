"""The routing trace stops at its size cap and stays a readable trace.
MLX-free."""

import numpy as np
import pytest

from jitengine_qwen3_6_35b_a3b_m5.moe.trace import MAX_BYTES, TraceWriter, read_trace

L, E = 4, 16
CAP = 4096


def _record_until_off(w: TraceWriter, rng, limit: int = 10_000) -> int:
    """Steps and lookups until the writer turns itself off; returns the lookups recorded."""
    n = 0
    while w.active and n < limit:
        w.step("decode_batched", 2, 2)
        w.call(n + 1, np.unique(rng.integers(0, L * E, 5)), None, True, n)
        n += 1
    return n


def test_the_trace_stops_at_its_size_cap_and_stays_readable(tmp_path):
    path = tmp_path / "t.trace"
    w = TraceWriter(str(path), flush_bytes=64, max_bytes=CAP)
    w.open_pool(8, L, E, 1000)
    rng = np.random.default_rng(0)
    n = _record_until_off(w, rng)
    st = w.stats()
    assert st["active"] is False, f"{n} lookups (far past the cap) and the trace is still on"
    assert st["error"] == f"size cap of {CAP} bytes reached"
    events_put = w.events
    for i in range(200):  # the engine keeps serving: later events are dropped, never raised
        w.step("decode_batched", 2, 2)
        w.call(n + i + 1, np.array([1, 2]), None, True, 0)
        w.flush()
    assert w.events == events_put
    w.close()
    size = path.stat().st_size
    assert 0 < size <= CAP
    assert size == w.written
    header, events = read_trace(str(path))
    ev = list(events)  # every event in the file parses whole
    assert header["slots"] == 8 and ev[0] == ("P", 8)
    calls = [e for e in ev if e[0] == "C"]
    assert 0 < len(calls) < n
    assert len(ev) < events_put  # the buffer that would pass the cap was dropped


def test_the_default_cap_is_one_gib(tmp_path):
    w = TraceWriter(str(tmp_path / "t.trace"))
    w.close()
    assert w.max_bytes == MAX_BYTES == 1024 << 20


@pytest.mark.parametrize("bad", [0, -1, 1.5, True])
def test_a_cap_that_is_not_a_positive_integer_is_refused_and_creates_nothing(bad, tmp_path):
    with pytest.raises(ValueError):
        TraceWriter(str(tmp_path / "t.trace"), max_bytes=bad)
    assert not (tmp_path / "t.trace").exists()


def test_serve_refuses_a_cap_that_is_not_positive(tmp_path, capsys):
    from jitengine_qwen3_6_35b_a3b_m5.cli import main

    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}")
    path = tmp_path / "t.trace"
    argv = ["serve", "--model-path", str(model), "--routing-trace", str(path)]
    rc = main([*argv, "--routing-trace-max-mib", "0"])
    err = capsys.readouterr().err
    assert rc == 2
    assert "error: --routing-trace-max-mib must be a positive integer" in err
    assert not path.exists()
