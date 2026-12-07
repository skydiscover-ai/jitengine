"""Loopback benchmark protocol and scoring, without a model or network."""

import importlib.util
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

PATH = Path(__file__).resolve().parents[2] / "benchmarks/qwen4/bench.py"
spec = importlib.util.spec_from_file_location("qwen4_evidence_bench", PATH)
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


def reply(answer="42, 17, 74", pt=62043):
    return {
        "model": "q4",
        "choices": [{"message": {"content": answer}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": pt, "completion_tokens": 9},
    }


def fake_server(args, flags):
    calls = []

    def request(_opener, base, path, body=None):
        assert base == args.base_url
        if path == "/v1/models":
            return {"data": [{"id": "different"}, {"id": "q4"}]}
        assert path == "/v1/chat/completions"
        prompt, key = bench.make_prompt("pair", len(calls), 3)
        assert body == dict(
            model="q4",
            temperature=0,
            stream=False,
            max_tokens=bench.MAX_OUTPUT,
            messages=[{"role": "user", "content": prompt}],
            **flags,
        )
        calls.append(body)
        return reply(", ".join(map(str, key)), pt=160)

    return request


class EvidenceBenchmarkTest(unittest.TestCase):
    def test_pairing(self):
        x = bench.make_prompt("paired-A", 0, 3)
        self.assertEqual(x, bench.make_prompt("paired-A", 0, 3))
        y = bench.make_prompt("paired-A", 1, 3)
        self.assertNotEqual(x[0].splitlines()[0], y[0].splitlines()[0])
        self.assertEqual(x[1], bench.make_prompt("paired-A", 0, 30)[1])

    def test_exact_model_not_first_or_similar(self):
        models = {"data": [{"id": "q4-old"}, {"id": "q4"}]}
        self.assertEqual(bench.select_model(models, "q4"), {"id": "q4"})
        with self.assertRaises(ValueError):
            bench.select_model(models, "q4-latest")

    def test_no_remote_or_redirect(self):
        self.assertEqual(bench.origin("http://[::1]:8000/v1"), "http://[::1]:8000")
        for value in (
            "http://example.org:8080",
            "http://10.0.0.1:8080",
            "http://user@127.0.0.1:9000",
            "http://127.0.0.1:8000/x",
            "http://127.0.0.1:8000?b=x",
            "http://127.0.0.1",
        ):
            with self.subTest(value=value), self.assertRaises(ValueError):
                bench.origin(value)
        with self.assertRaises(ValueError):
            bench.NoRedirect().redirect_request(None, None, 302, "", {}, "http://example.org")

    def test_scoring_and_invalid_requests(self):
        def score(out):
            return bench.score(out, "q4", [42, 17, 74], True, "omlx")

        self.assertTrue(score(reply())["correct"])
        self.assertEqual(score(reply("42, 17, 0"))["fields_correct"], 2)
        self.assertFalse(score(reply("Here it is: 42, 17, 74"))["correct"])
        bad_reason = reply()
        bad_reason["choices"][0]["finish_reason"] = "length"
        reasoning = reply()
        reasoning["choices"][0]["message"]["reasoning_content"] = "..."
        invalid_usage = reply()
        invalid_usage["usage"]["completion_tokens"] = False
        for out in (
            reply(pt=4096),
            reply(pt=65537),
            reply() | {"model": "q4-old"},
            reply() | {"truncated": True},
            invalid_usage,
            reasoning,
            bad_reason,
        ):
            with self.subTest(out=out), self.assertRaises(ValueError):
                score(out)

    def test_requests_score_with_synthetic_data_only(self):
        for mode, flags in (
            ("omlx", {"chat_template_kwargs": {"enable_thinking": False}}),
            ("ollama", {"reasoning_effort": "none"}),
            ("server-default", {}),
        ):
            args = SimpleNamespace(
                base_url="http://127.0.0.1:8080",
                model="q4",
                profile="smoke",
                thinking_mode=mode,
                repeat=2,
                run_id="pair",
                rows=3,
            )
            result = {"trials": []}
            with patch.object(bench, "request", fake_server(args, flags)):
                bench.run(args, result)
            self.assertTrue(result["valid"])
            self.assertEqual(result["exact_correct"], 2)
            self.assertNotEqual(
                result["trials"][0]["prompt_sha256"], result["trials"][1]["prompt_sha256"]
            )


if __name__ == "__main__":
    unittest.main()
