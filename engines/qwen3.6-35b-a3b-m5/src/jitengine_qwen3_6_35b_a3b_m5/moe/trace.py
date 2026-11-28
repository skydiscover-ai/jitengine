"""The routing trace: `serve --routing-trace PATH` records every expert-pool lookup. MLX-free.

The trace records every `ensure` call (its unique ids, the pairs each serves, whether the fill
succeeded, and a checksum of the slots it returned) plus a marker per step, so pool sizes and
eviction rules can be compared offline (`moe/replay.py`):

    python -m jitengine_qwen3_6_35b_a3b_m5.moe.residency PATH [--slots N ...]
        [--rule recorded|current|legacy|c3]

Layout, little-endian: b"JTRACE01", u32 header length, a JSON header (layers, experts,
record_bytes, the first pool's rule as decay_tokens = decay_steps, decay_factor,
prefill_weight and, when not 1, decay_den, gid_dtype, kinds; a header without prefill_weight was
recorded under LEGACY_RULE; `rule_policy: "sized-v2"` and its three constants mean every pool ran
`rule_for` at its size, "sized-v1" `rule_for_v1`, otherwise every pool ran the header's rule),
then events,
each a one-byte tag:
  b"P" u32 slots                    a new pool (startup or a resize): replay starts a fresh index
  b"S" u8 kind u32 rows u32 tokens  a step opens; the calls after it belong to `kinds[kind]`
  b"C"/b"c" u32 clock u8 ok u32 crc u32 n, n gids, n pair counts (u16 for "C", u32 for "c")
  b"Z"                              the warm-start seed ended: use counts, hits and misses reset
A pool that prefetches (moe/prefetch.py; header "version" 2 with a "prefetch" object: cap, k,
policy, horizon, reserve; older traces also carry cap2, which must be 0 to replay)
adds, with slots as u32:
  b"Q" u32 slots u32 reserve        a new pool with a reserve region of `reserve` slots
  b"I" u32 clock u16 target u32 n, n gids, n slots
                                    prefetch reads of layer `target` issued into reserve slots
  b"H" u32 clock u32 nh u32 np, nh + np gids, nh + np slots
                                    before call `clock`: nh landed records it harvests; np is 0
                                    (traces recorded under the removed policy puball list the
                                    records it published unrequested there; replay refuses them)
  b"D" u32 n, n slots               reserve slots given back (their reads ended unused or failed)
A pool without one writes exactly the version-1 stream.
"""

from __future__ import annotations

import errno
import json
import logging
import os
import struct
import threading
from collections import deque

import numpy as np

from jitengine_qwen3_6_35b_a3b_m5.moe.residency import RULE, EvictionRule, policy_header, rule_for

MAGIC = b"JTRACE01"
VERSION = 1
KINDS = ("seed", "decode_batched", "decode_solo", "prefill", "score")
FLUSH_BYTES = 4 << 20  # the model thread hands its trace buffer to the writer at this size
BACKLOG_BYTES = 8 << 20  # handed over but not yet written: more turns tracing off
MAX_BYTES = 1024 << 20  # the file never grows past this (`serve --routing-trace-max-mib`)

logger = logging.getLogger(__name__)


class TraceWriter:
    """Records routing events to `path`; a failed write never fails, delays or blocks the engine.

    The model thread appends events to a host buffer and hands it over (`flush`, also called at
    `flush_bytes`) to a writer thread, the only code that touches the file. A write error, or a
    writer more than BACKLOG_BYTES behind, turns tracing off for good: logged once, shown in
    `stats()` (`active`, `error`), every unwritten byte dropped, and the file cut back to its last
    whole buffer so it stays a readable trace prefix. A buffer that would take the file past
    `max_bytes` turns it off the same way, except that the buffers already handed over (they fit)
    are still written. Host memory stays under flush_bytes + BACKLOG_BYTES (plus one event).
    `flush` and `close` run on the model thread, or after it stopped.

    `path` must not exist: the trace is created owner-only (0600) and never follows a symlink or
    truncates a file (it fingerprints the prompts and outputs it served).
    """

    def __init__(self, path: str, flush_bytes: int | None = None, max_bytes: int | None = None):
        max_bytes = MAX_BYTES if max_bytes is None else max_bytes
        if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes <= 0:
            raise ValueError(
                f"routing trace max_bytes must be a positive integer, got {max_bytes!r}"
            )
        self.max_bytes = max_bytes
        self.path = os.path.abspath(path)
        fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        self._f = os.fdopen(fd, "wb", buffering=0)  # fail at startup, not at the first step
        self.flush_bytes = flush_bytes  # None: the module's FLUSH_BYTES
        self._buf = bytearray()  # the model thread's
        self._cv = threading.Condition()
        self._chunks: deque[bytearray] = deque()  # handed over, not yet written (under _cv)
        self._owed = 0  # their bytes
        self._stopping = False
        self._header = False
        self._gid = "<u2"
        self.events = 0
        self.bytes = 0
        self.written = 0  # bytes on disk, whole buffers only
        self.active = True
        self.error: str | None = None
        self.closed = False
        self._writer = threading.Thread(target=self._write_loop, name="routing-trace", daemon=True)
        self._writer.start()

    def open_pool(
        self,
        slots: int,
        num_layers: int,
        num_experts: int,
        record_bytes: int,
        rule: EvictionRule = RULE,
        policy: bool = False,
        reserve: int = 0,
        prefetch: dict | None = None,
    ) -> None:
        """A pool of `slots` slots under `rule` starts (the first one also writes the header).

        `policy`: every pool's rule is `rule_for(slots, ids)`, recorded as such in the header, so a
        replay re-derives the rule at each pool (a resize changes it); `rule` must equal it.
        """
        num_ids = int(num_layers) * int(num_experts)
        if policy and rule != rule_for(slots, num_ids):
            raise ValueError(f"pool of {slots} slots runs {rule}, not the policy's rule")
        if not self._header:
            self._gid = "<u2" if num_ids <= 0xFFFF else "<u4"
            head = {
                "version": VERSION if prefetch is None else 2,
                "layers": int(num_layers),
                "experts": int(num_experts),
                "slots": int(slots),
                "record_bytes": int(record_bytes),
                "decay_tokens": int(rule.decay_steps),
                "decay_factor": float(rule.decay_factor),
                "prefill_weight": float(rule.prefill_weight),
                "gid_dtype": self._gid,
                "kinds": list(KINDS),
            }
            if rule.decay_den != 1:
                head["decay_den"] = int(rule.decay_den)
            if policy:
                head.update(policy_header())
            if prefetch is not None:
                head["prefetch"] = dict(prefetch)
            head = json.dumps(head, sort_keys=True).encode()
            self._put(MAGIC + struct.pack("<I", len(head)) + head)
            self._header = True
        if reserve:
            self._put(b"Q" + struct.pack("<II", int(slots), int(reserve)))
        else:
            self._put(b"P" + struct.pack("<I", int(slots)))

    def step(self, kind: str, rows: int, tokens: int) -> None:
        self._put(b"S" + struct.pack("<BII", KINDS.index(kind), int(rows), int(tokens)))

    def call(self, clock: int, gids: np.ndarray, counts, ok: bool, crc: int) -> None:
        n = int(gids.size)
        if counts is None:
            counts = np.zeros(n, dtype=np.int64)
        wide = n and int(counts.max()) > 0xFFFF
        self._put(
            (b"c" if wide else b"C")
            + struct.pack("<IBII", int(clock), 1 if ok else 0, int(crc), n)
            + np.ascontiguousarray(gids, dtype=self._gid).tobytes()
            + np.ascontiguousarray(counts, dtype="<u4" if wide else "<u2").tobytes()
        )

    def end_seed(self) -> None:
        self._put(b"Z")

    def issue(self, clock: int, target: int, gids: np.ndarray, rslots: np.ndarray) -> None:
        self._put(
            b"I"
            + struct.pack("<IHI", int(clock), int(target), int(gids.size))
            + np.ascontiguousarray(gids, dtype=self._gid).tobytes()
            + np.ascontiguousarray(rslots, dtype="<u4").tobytes()
        )

    def harvest(self, clock: int, harvest: dict) -> None:
        self._put(
            b"H"
            + struct.pack("<III", int(clock), len(harvest), 0)
            + np.asarray([int(x) for x in harvest], dtype=self._gid).tobytes()
            + np.asarray([int(x) for x in harvest.values()], dtype="<u4").tobytes()
        )

    def discard(self, rslots) -> None:
        self._put(b"D" + struct.pack("<I", len(rslots)) + np.asarray(rslots, dtype="<u4").tobytes())

    def _put(self, b: bytes) -> None:
        if not self.active or self.closed:
            if self._buf:
                self._buf = bytearray()  # tracing is off: drop, never grow
            return
        self._buf += b
        self.events += 1
        self.bytes += len(b)
        if len(self._buf) >= (FLUSH_BYTES if self.flush_bytes is None else self.flush_bytes):
            self.flush()

    def flush(self) -> None:
        """Hand the buffered events to the writer thread. Never writes, waits or raises."""
        if not self._buf:
            return
        chunk, self._buf = self._buf, bytearray()
        with self._cv:
            if not self.active:
                return
            if self.written + self._owed + len(chunk) > self.max_bytes:
                self._turn_off(f"size cap of {self.max_bytes} bytes reached", drop=False)
                return
            if self._owed + len(chunk) > BACKLOG_BYTES:
                self._turn_off(f"the writer fell more than {BACKLOG_BYTES} bytes behind")
                return
            self._chunks.append(chunk)
            self._owed += len(chunk)
            self._cv.notify_all()

    def sync(self, timeout_s: float | None = None) -> bool:
        """Wait until every handed-over buffer is written or tracing is off; False on timeout."""
        with self._cv:
            return self._cv.wait_for(lambda: not self._chunks or not self.active, timeout_s)

    def close(self, timeout_s: float = 30.0) -> None:
        """Hand over what is buffered, let the writer finish it, and close the file."""
        if self.closed:
            return
        self.flush()
        self.closed = True
        with self._cv:
            self._stopping = True
            self._cv.notify_all()
        self._writer.join(timeout_s)
        if self._writer.is_alive():
            logger.warning(f"[trace] {self.path}: the writer is still busy after {timeout_s:.0f}s")

    def stats(self) -> dict:
        return {
            "path": self.path,
            "active": self.active and not self.closed,
            "error": self.error,
            "events": self.events,
            "bytes": self.bytes,
            "written_bytes": self.written,
        }

    def _turn_off(self, why: str, drop: bool = True) -> None:
        """Under `_cv`: stop tracing for good and drop every unwritten buffer (`drop`), or let the
        writer finish the ones already handed over."""
        if self.active:
            self.active = False
            self.error = why
            logger.error(
                f"[trace] routing trace {self.path} turned off: {why}; the engine keeps serving"
            )
        if drop:
            self._chunks.clear()
            self._owed = 0
        self._cv.notify_all()

    def _write_loop(self) -> None:
        """The writer thread: write each handed-over buffer whole, in order, until closed."""
        try:
            while True:
                with self._cv:
                    self._cv.wait_for(lambda: self._chunks or self._stopping or not self.active)
                    if not self._chunks:
                        return
                    chunk = self._chunks[0]
                try:
                    with memoryview(chunk) as view:
                        done = 0
                        while done < len(view):
                            n = self._f.write(view[done:])
                            if not n:
                                raise OSError(errno.EIO, "short write")
                            done += n
                except OSError as exc:
                    with self._cv:
                        self._turn_off(f"{type(exc).__name__}: {exc}")
                    try:
                        os.ftruncate(self._f.fileno(), self.written)  # end on a whole buffer
                    except OSError:
                        pass
                    return
                with self._cv:
                    self.written += len(chunk)
                    if self._chunks and self._chunks[0] is chunk:
                        self._chunks.popleft()
                        self._owed -= len(chunk)
                    self._cv.notify_all()
        finally:
            try:
                self._f.close()
            except OSError:
                pass


def read_trace(path: str):  # noqa: PLR0915
    """(header, events): events yields ("P", slots) | ("S", kind, rows, tokens) |
    ("C", clock, ok, crc, gids, counts) | ("Z",), and from a prefetching pool ("Q", slots,
    reserve) | ("I", clock, target, gids, slots) | ("H", clock, harvest {gid: slot},
    publish [(gid, slot)]) | ("D", slots)."""
    data = open(path, "rb").read()
    if data[:8] != MAGIC:
        raise ValueError(f"{path}: not a routing trace (bad magic)")
    (hlen,) = struct.unpack_from("<I", data, 8)
    header = json.loads(data[12 : 12 + hlen])
    gid = np.dtype(header["gid_dtype"])
    kinds = header["kinds"]

    def events():  # noqa: PLR0915
        o = 12 + hlen
        while o < len(data):
            tag = data[o : o + 1]
            o += 1
            if tag == b"P":
                (slots,) = struct.unpack_from("<I", data, o)
                o += 4
                yield ("P", slots)
            elif tag == b"S":
                k, rows, tokens = struct.unpack_from("<BII", data, o)
                o += 9
                yield ("S", kinds[k], rows, tokens)
            elif tag in (b"C", b"c"):
                clock, ok, crc, n = struct.unpack_from("<IBII", data, o)
                o += 13
                gids = np.frombuffer(data, dtype=gid, count=n, offset=o).astype(np.int64)
                o += n * gid.itemsize
                cd = np.dtype("<u4" if tag == b"c" else "<u2")
                counts = np.frombuffer(data, dtype=cd, count=n, offset=o).astype(np.int64)
                o += n * cd.itemsize
                yield ("C", clock, bool(ok), crc, gids, counts)
            elif tag == b"Z":
                yield ("Z",)
            elif tag == b"Q":
                slots, reserve = struct.unpack_from("<II", data, o)
                o += 8
                yield ("Q", slots, reserve)
            elif tag == b"I":
                clock, target, n = struct.unpack_from("<IHI", data, o)
                o += 10
                gids = np.frombuffer(data, dtype=gid, count=n, offset=o).astype(np.int64)
                o += n * gid.itemsize
                rs = np.frombuffer(data, dtype="<u4", count=n, offset=o).astype(np.int64)
                o += 4 * n
                yield ("I", clock, target, gids, rs)
            elif tag == b"H":
                clock, nh, npub = struct.unpack_from("<III", data, o)
                o += 12
                n = nh + npub
                g = np.frombuffer(data, dtype=gid, count=n, offset=o).astype(np.int64).tolist()
                o += n * gid.itemsize
                r = np.frombuffer(data, dtype="<u4", count=n, offset=o).astype(np.int64).tolist()
                o += 4 * n
                yield ("H", clock, dict(zip(g[:nh], r[:nh])), list(zip(g[nh:], r[nh:])))
            elif tag == b"D":
                (n,) = struct.unpack_from("<I", data, o)
                o += 4
                rs = np.frombuffer(data, dtype="<u4", count=n, offset=o).astype(np.int64).tolist()
                o += 4 * n
                yield ("D", rs)
            else:
                raise ValueError(f"{path}: unknown event tag {tag!r} at byte {o - 1}")

    return header, events()
