"""The built-in defaults follow the host's RAM (`args.host_defaults`, sysconf, no chip detection):
at <= 16 GiB the 16gb-m5 profile's values and prefetch tuning, otherwise the M2 build's (the
24gb-static values, prefetch off). Each is origin `default`, beneath --profile, --config and flags."""

import json
import os

import pytest

from jitengine_qwen3_6_35b_a3b_m5 import cli
from jitengine_qwen3_6_35b_a3b_m5.engine import args
from jitengine_qwen3_6_35b_a3b_m5.memory import defaults as budget

GIB, MIB = 1 << 30, 1 << 20
ADOPTED = {"prefetch_cap": 13, "prefetch_horizon": 32, "prefetch_policy": "pubreq"}
M2 = {"memory_budget_bytes": 18 * GIB, "mode": "auto", "scratch_bytes": 1 * GIB,
      "host_bytes": 768 * MIB, "safety_bytes": 512 * MIB}  # fmt: skip


def _host(monkeypatch, memory_bytes):
    """Pin the host's RAM and rebuild the host-derived defaults as an import on it would."""
    real = os.sysconf
    if memory_bytes is None:

        def fake(name):
            if name == "SC_PHYS_PAGES":
                raise ValueError("unsupported")
            return real(name)
    else:
        pages = memory_bytes // real("SC_PAGE_SIZE")

        def fake(name):
            return pages if name == "SC_PHYS_PAGES" else real(name)

    monkeypatch.setattr(os, "sysconf", fake)
    keys, tuning = args.host_defaults()
    for k, v in keys.items():
        monkeypatch.setitem(args.BUILTIN, k, v)
    for k, v in args.engine_options(keys).items():
        monkeypatch.setitem(args.DEFAULTS, k, v)
    monkeypatch.setattr(args, "BUILTIN_TUNING", tuning)


def _print_config(argv, capsys):
    assert cli.main(["serve", "--print-config", *argv]) == 0
    return json.loads(capsys.readouterr().out)


# ---------------------------------------------------------------- the function
@pytest.mark.parametrize("memory_bytes", [8 * GIB, 16 * GIB, None])
def test_a_host_with_at_most_16_gib_gets_the_16gb_m5_values(monkeypatch, memory_bytes):
    _host(monkeypatch, memory_bytes)
    keys, tuning = args.host_defaults()
    profile = args.load_profile("16gb-m5")
    assert keys == {k: profile[k] for k in keys}
    assert tuning == args.profile_tuning("16gb-m5") == ADOPTED
    assert budget.host_default_budget_bytes() == 8 * GIB


@pytest.mark.parametrize("memory_bytes", [16 * GIB + (1 << 14), 24 * GIB, 64 * GIB])
def test_a_larger_host_gets_the_m2_defaults_with_prefetch_off(monkeypatch, memory_bytes):
    _host(monkeypatch, memory_bytes)
    keys, tuning = args.host_defaults()
    assert keys == M2 and tuning == {}
    static = args.load_profile("24gb-static")
    assert keys["memory_budget_bytes"] == static["memory_budget_bytes"]
    assert keys["mode"] == static["mode"]
    assert budget.host_default_budget_bytes() == 18 * GIB


def test_host_memory_is_0_when_sysconf_fails(monkeypatch):
    _host(monkeypatch, None)
    assert budget.host_memory_bytes() == 0


def test_this_hosts_import_time_defaults_are_its_host_defaults():
    # a fresh interpreter: the autouse fixture pins 24 GiB in this one
    import subprocess
    import sys

    code = (
        "import json; from jitengine_qwen3_6_35b_a3b_m5.engine import args as a; k, t = a.host_defaults();"
        "print(json.dumps([{x: a.BUILTIN[x] for x in k} == k, a.BUILTIN_TUNING == t,"
        " a.DEFAULTS['process_budget_bytes'] == k['memory_budget_bytes'],"
        " a.DEFAULTS['mode'] == k['mode']]))"
    )
    src = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(args.__file__))))
    env = {**os.environ, "PYTHONPATH": src}
    r = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=60, env=env
    )
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout) == [True, True, True, True]


# ---------------------------------------------------------------- serve --print-config at 16 GiB
def test_print_config_on_a_16_gib_host_is_16gb_m5_with_origin_default(monkeypatch, capsys):
    _host(monkeypatch, 16 * GIB)
    doc = _print_config([], capsys)
    cfg, origin = doc["resolved"], doc["origins"]
    profile = args.load_profile("16gb-m5")
    assert {k: cfg[k] for k in profile} == profile
    assert set(cfg) - set(profile) == {"build_expert_pack", "model_path"}
    assert set(origin.values()) == {"default"}
    assert doc["tuning"] == ADOPTED and set(doc["tuning_origins"].values()) == {"default"}
    doc = _print_config(["--prefetch-cap", "0"], capsys)
    assert doc["tuning"]["prefetch_cap"] == 0 and doc["tuning_origins"]["prefetch_cap"] == "flag"


def test_the_scored_command_on_a_16_gib_host(monkeypatch, capsys):
    _host(monkeypatch, 16 * GIB)
    flags = ["--mode", "offload", "--memory-budget-gib", "8", "--port", "8080"]
    doc = _print_config(flags, capsys)
    assert doc["resolved"] == {
        **args.load_profile("16gb-m5"),
        "build_expert_pack": False,
        "model_path": args.BUILTIN["model_path"],
    }
    assert doc["tuning"] == ADOPTED
    assert {k for k, o in doc["origins"].items() if o == "flag"} == {
        "mode", "memory_budget_bytes", "port",
    }  # fmt: skip


def test_config_flags_and_a_named_profile_beat_the_16_gib_defaults(monkeypatch, tmp_path, capsys):
    _host(monkeypatch, 16 * GIB)
    conf = tmp_path / "c.json"
    conf.write_text(json.dumps({"schema_version": 1, "host_bytes": 1 << 30}))
    doc = _print_config(["--config", str(conf), "--max-slots", "4"], capsys)
    cfg, origin = doc["resolved"], doc["origins"]
    assert cfg["host_bytes"] == 1 << 30 and origin["host_bytes"].startswith("config:")
    assert cfg["max_slots"] == 4 and origin["max_slots"] == "flag"
    assert (cfg["scratch_bytes"], origin["scratch_bytes"]) == (384 * MIB, "default")
    doc = _print_config(["--profile", "24gb-static"], capsys)
    assert (doc["resolved"]["memory_budget_bytes"], doc["resolved"]["mode"]) == (18 * GIB, "auto")
    assert doc["tuning"] == {}


def test_create_engine_defaults_on_a_16_gib_host_have_no_prefetch(monkeypatch):
    _host(monkeypatch, 16 * GIB)
    o = args.resolve_options({})
    assert (o["process_budget_bytes"], o["mode"]) == (8 * GIB, "offload")
    assert (o["scratch_bytes"], o["host_bytes"], o["safety_bytes"]) == (
        384 * MIB, 640 * MIB, 211 * MIB,
    )  # fmt: skip
    assert not o.get("prefetch_cap")


# ---------------------------------------------------------------- serve --print-config at 24 GiB
def test_print_config_on_a_24_gib_host_is_the_m2_defaults(monkeypatch, capsys):
    _host(monkeypatch, 24 * GIB)
    doc = _print_config([], capsys)
    cfg, origin = doc["resolved"], doc["origins"]
    assert {k: cfg[k] for k in M2} == M2 and cfg["memory_policy"] == "static"
    assert set(origin.values()) == {"default"}
    assert doc["tuning"] == {}


def test_no_machine_detection_module():
    with pytest.raises(ImportError):
        __import__("jitengine_qwen3_6_35b_a3b_m5.engine.machine")


# ---------------------------------------------------------------- named profiles
@pytest.mark.parametrize("name", ["24gb-static", "24gb-adaptive", "16gb-m5"])
def test_named_profiles_are_host_independent(monkeypatch, capsys, name):
    docs = {}
    for memory_bytes in (8 * GIB, 16 * GIB, 24 * GIB, 64 * GIB, None):
        _host(monkeypatch, memory_bytes)
        docs[memory_bytes] = _print_config(["--profile", name], capsys)
    first = docs[24 * GIB]
    for doc in docs.values():
        assert doc == first
    cfg, origin = first["resolved"], first["origins"]
    profile = args.load_profile(name)
    assert {k: cfg[k] for k in profile} == profile
    assert {origin[k] for k in profile} == {f"profile:{name}"}
    if name.startswith("24gb"):
        # what the M2 build resolves: its scratch, host and safety beneath the profile, no prefetch
        assert (cfg["scratch_bytes"], cfg["host_bytes"], cfg["safety_bytes"]) == (
            1 * GIB, 768 * MIB, 512 * MIB,
        )  # fmt: skip
        assert first["tuning"] == {}
    else:
        assert first["tuning"] == ADOPTED
