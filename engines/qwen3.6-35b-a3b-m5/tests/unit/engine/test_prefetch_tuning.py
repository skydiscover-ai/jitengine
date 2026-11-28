"""The 16gb-m5 prefetch tuning: on by default on a <= 16 GiB host and under that profile, off on a
larger host and under the 24 GB profiles, `serve --prefetch-*` flags above it, and never a
configuration key."""

import json
import os

import pytest

from jitengine_qwen3_6_35b_a3b_m5 import cli
from jitengine_qwen3_6_35b_a3b_m5.engine import args

ADOPTED = {"prefetch_cap": 13, "prefetch_horizon": 32, "prefetch_policy": "pubreq"}


def _print_config(argv, capsys):
    assert cli.main(["serve", "--print-config", *argv]) == 0
    return json.loads(capsys.readouterr().out)


def _host_gib(monkeypatch, gib):
    real = os.sysconf
    pages = (gib << 30) // real("SC_PAGE_SIZE")
    monkeypatch.setattr(os, "sysconf", lambda n: pages if n == "SC_PHYS_PAGES" else real(n))
    monkeypatch.setattr(args, "BUILTIN_TUNING", args.host_defaults()[1])


def test_the_builtin_defaults_turn_prefetch_on_at_16_gib_only(monkeypatch, capsys):
    assert _print_config([], capsys)["tuning"] == {}  # conftest: a 24 GiB host
    _host_gib(monkeypatch, 16)
    doc = _print_config([], capsys)
    assert doc["tuning"] == ADOPTED
    assert set(doc["tuning_origins"].values()) == {"default"}
    assert not any(k.startswith("prefetch") for k in doc["resolved"])  # not configuration
    doc = _print_config(["--prefetch-cap", "0"], capsys)
    assert doc["tuning"]["prefetch_cap"] == 0 and doc["tuning_origins"]["prefetch_cap"] == "flag"


def test_the_24gb_profiles_do_not_prefetch(capsys):
    assert _print_config(["--profile", "24gb-static"], capsys)["tuning"] == {}
    assert _print_config(["--profile", "24gb-adaptive"], capsys)["tuning"] == {}
    doc = _print_config(["--profile", "16gb-m5"], capsys)
    assert doc["tuning"] == ADOPTED
    assert set(doc["tuning_origins"].values()) == {"profile:16gb-m5"}
    argv = ["--profile", "24gb-static", "--prefetch-cap", "8", "--prefetch-policy", "pubreq"]
    doc = _print_config(argv, capsys)
    assert doc["tuning"] == {"prefetch_cap": 8, "prefetch_policy": "pubreq"}
    doc = _print_config(["--prefetch-cap", "8", "--prefetch-horizon", "16"], capsys)
    assert doc["tuning"] == {"prefetch_cap": 8, "prefetch_horizon": 16}


def test_the_prefetch_policy_flag_accepts_only_pubreq(capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["serve", "--print-config", "--prefetch-policy", "puball"])
    assert exc.value.code == 2 and "invalid choice: 'puball'" in capsys.readouterr().err


def test_bad_prefetch_options_are_refused():
    with pytest.raises(args.ConfigError):
        args.resolve_tuning(None, {"prefetch_cap": -1})
    with pytest.raises(ValueError):
        args.resolve_options({"prefetch_policy": "everything"})
    with pytest.raises(ValueError):
        args.resolve_options({"prefetch_policy": "puball"})
    assert args.resolve_options({"prefetch_cap": 13})["prefetch_cap"] == 13
