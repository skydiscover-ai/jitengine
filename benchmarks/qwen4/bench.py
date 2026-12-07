"""Paired, synthetic evidence QA for explicitly identified local chat servers. Stdlib only."""

import argparse
import hashlib
import ipaddress
import json
import random
import re
import statistics
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

SUITE = "qwen4-evidence-v1"
MAX_OUTPUT = 64
COLORS = "red blue black white green gold".split()
DEFAULT_ROWS = {"smoke": 8, "long": 2480}


def origin(value):
    p = urllib.parse.urlsplit(value)
    if (
        p.scheme != "http"
        or not p.hostname
        or p.username is not None
        or p.password is not None
        or p.query
        or p.fragment
        or p.path.rstrip("/") not in ("", "/v1")
    ):
        raise ValueError("use http://LOOPBACK_IP:PORT (optionally /v1)")
    if not ipaddress.ip_address(p.hostname).is_loopback or p.port is None:
        raise ValueError("only literal loopback IPs with an explicit port are supported")
    return f"http://{p.netloc}"


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError(f"redirect refused (HTTP {code})")


def make_prompt(run_id, trial, rows):
    # Same trial = same bytes across servers. New trial = a fresh first line and control table.
    nonce = hashlib.sha256(f"{SUITE}/{run_id}/{trial}".encode()).hexdigest()[:20]
    rng = random.Random(nonce)
    a, b, c, d = (rng.randint(21, 86) for _ in range(4))
    lines = [
        f"Run {nonce}. Read the control-color table and three assay notes.",
        "The control colors are not assay counts. Use only notes marked FINAL.",
        f"Assay A (FINAL): {a} samples received, 7 rejected.",
    ]
    for row in range(rows):
        if row == rows // 2:
            lines.extend([f"Assay B (DRAFT): {b + 3} passed.", f"Assay B (FINAL): {b} passed."])
        lines.append(" ".join(rng.choices(COLORS, k=24)))
    lines.extend(
        [
            f"Assay C (FINAL): {c} passed in batch one, {d} in disjoint batch two.",
            "How many passed A, B and C respectively? For A, all non-rejected samples passed.",
            "Return exactly three comma-separated integers in A,B,C order and nothing else.",
        ]
    )
    return "\n".join(lines), [a - 7, b, c + d]


def request(opener, base, path, body=None):
    req = urllib.request.Request(
        base + path,
        data=None if body is None else json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with opener.open(req, timeout=900) as r:
        return json.load(r)


def select_model(listing, model):
    matches = [m for m in listing["data"] if m.get("id") == model]
    if len(matches) != 1:
        raise ValueError(
            f"/v1/models must expose one exact match for {model!r}; found {len(matches)}"
        )
    return matches[0]


def score(out, model, expected, long_profile, mode):
    if out.get("model") != model:
        raise ValueError(f"served model mismatch: {out.get('model')!r} != {model!r}")
    choice, usage = out["choices"][0], out["usage"]
    if choice.get("finish_reason") != "stop" or out.get("truncated") or choice.get("truncated"):
        raise ValueError(f"incomplete response (finish={choice.get('finish_reason')!r})")
    pt, ct = usage["prompt_tokens"], usage["completion_tokens"]
    if type(pt) is not int or pt <= 0 or type(ct) is not int or not 1 <= ct <= MAX_OUTPUT:
        raise ValueError(f"invalid token usage {usage}")
    if long_profile and not 60_000 <= pt <= 65_536:
        raise ValueError(
            f"requested long profile but reported prompt_tokens={pt} outside 60000..65536"
        )
    msg = choice["message"]
    answer = msg["content"]
    if not isinstance(answer, str):
        raise ValueError("missing text response")
    thought = bool(
        msg.get("reasoning_content")
        or msg.get("reasoning")
        or "<think>" in answer.lower()
        or (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
    )
    if thought and mode != "server-default":
        raise ValueError("reasoning returned despite requested off setting")
    match = re.fullmatch(r"\s*([0-9]+)\s*,\s*([0-9]+)\s*,\s*([0-9]+)\s*", answer)
    got = list(map(int, match.groups())) if match else []
    return dict(
        correct=got == expected,
        fields_correct=sum(a == b for a, b in zip(got, expected)),
        answer=answer,
        expected=expected,
        served_model=out["model"],
        prompt_tokens=pt,
        output_tokens=ct,
        finish_reason=choice["finish_reason"],
        visible_reasoning=thought,
    )


def run(args, result):
    base = origin(args.base_url)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    model = select_model(request(opener, base, "/v1/models"), args.model)
    limit = model.get("max_model_len")
    if args.profile == "long" and type(limit) is int and 0 < limit < 60_000 + MAX_OUTPUT:
        raise ValueError(f"advertised model context {limit} is too short for the long profile")
    for i in range(args.repeat):
        prompt, key = make_prompt(args.run_id, i, args.rows)
        body = dict(
            model=args.model,
            messages=[dict(role="user", content=prompt)],
            temperature=0,
            stream=False,
            max_tokens=MAX_OUTPUT,
        )
        if args.thinking_mode == "omlx":
            body["chat_template_kwargs"] = {"enable_thinking": False}
        elif args.thinking_mode == "ollama":
            body["reasoning_effort"] = "none"
        row = dict(
            trial=i + 1,
            prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
            prompt_bytes=len(prompt.encode()),
            phase="first-observed" if i == 0 else "subsequent",
        )
        result["trials"].append(row)
        t = time.perf_counter()
        try:
            reply = request(opener, base, "/v1/chat/completions", body)
        finally:
            row["wall_seconds"] = round(time.perf_counter() - t, 6)
        row.update(score(reply, args.model, key, args.profile == "long", args.thinking_mode))
    trials = result["trials"]
    result.update(
        valid=True,
        exact_correct=sum(r["correct"] for r in trials),
        n=len(trials),
        median_wall_seconds=statistics.median(r["wall_seconds"] for r in trials),
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("base-url", "model", "label", "revision", "quant", "run-id"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--profile", choices=DEFAULT_ROWS, default="smoke")
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument(
        "--rows",
        type=int,
        help="override table rows; long still requires measured 60k..65536 prompt tokens",
    )
    p.add_argument(
        "--thinking-mode", choices=("omlx", "ollama", "server-default"), default="server-default"
    )
    args = p.parse_args(argv)
    args.rows = DEFAULT_ROWS[args.profile] if args.rows is None else args.rows
    if not 1 <= args.repeat <= 100 or not 1 <= args.rows <= 4000:
        p.error("repeat must be 1..100 and rows 1..4000")
    result = dict(
        suite=SUITE,
        valid=False,
        label=args.label,
        model=args.model,
        declared_revision=args.revision,
        declared_quant=args.quant,
        thinking_mode=args.thinking_mode,
        profile=args.profile,
        rows=args.rows,
        run_id=args.run_id,
        requested_trials=args.repeat,
        trials=[],
    )
    try:
        run(args, result)
    except (OSError, ValueError, KeyError, TypeError, IndexError) as e:
        result["error"] = f"{type(e).__name__}: {e}"
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result["valid"] else 1


if __name__ == "__main__":
    sys.exit(main())
