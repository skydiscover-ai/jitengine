"""The routing trace file is private and never replaces a file. MLX-free."""

import os
import stat

import pytest

from jitengine_qwen3_6_35b_a3b_m5.moe.trace import TraceWriter

KEEP = b"operator data\n"


def test_a_new_trace_is_owner_only_whatever_the_umask(tmp_path):
    old = os.umask(0o022)
    try:
        w = TraceWriter(str(tmp_path / "t.trace"))
    finally:
        os.umask(old)
    w.close()
    assert stat.S_IMODE(os.stat(tmp_path / "t.trace").st_mode) == 0o600


def test_an_existing_file_is_refused_and_keeps_its_bytes(tmp_path):
    path = tmp_path / "t.trace"
    path.write_bytes(KEEP)
    with pytest.raises(FileExistsError):
        TraceWriter(str(path))
    assert path.read_bytes() == KEEP


def test_a_symlink_is_not_followed(tmp_path):
    target = tmp_path / "victim"
    target.write_bytes(KEEP)
    (tmp_path / "t.trace").symlink_to(target)
    with pytest.raises(OSError):
        TraceWriter(str(tmp_path / "t.trace"))
    assert target.read_bytes() == KEEP


def test_a_dangling_symlink_creates_nothing(tmp_path):
    target = tmp_path / "absent"
    (tmp_path / "t.trace").symlink_to(target)
    with pytest.raises(OSError):
        TraceWriter(str(tmp_path / "t.trace"))
    assert not os.path.lexists(target)


@pytest.mark.parametrize("kind", ["file", "symlink"])
def test_serve_refuses_an_existing_trace_path_with_a_cli_error(kind, tmp_path, capsys):
    from jitengine_qwen3_6_35b_a3b_m5.cli import main

    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}")
    path = tmp_path / "t.trace"
    if kind == "file":
        path.write_bytes(KEEP)
    else:
        path.symlink_to(tmp_path / "absent")
    rc = main(["serve", "--model-path", str(model), "--routing-trace", str(path)])
    err = capsys.readouterr().err
    assert rc == 2
    assert "error: --routing-trace" in err and "already exists" in err
    assert "Traceback" not in err
    if kind == "file":
        assert path.read_bytes() == KEEP
    else:
        assert not os.path.lexists(tmp_path / "absent")
