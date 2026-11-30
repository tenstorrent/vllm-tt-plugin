#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
"""Event simulation of a closed-loop load on the Flash-Next serving engine, to compare prefill scheduling policies
without the Galaxy.

Engine (vllm-tt-plugin lane coordinator + model, as measured 2026-11-28 on g12):
- every step is a prefill step or a decode step (the mesh cannot mix them);
- a prefill step of exactly one new request with no other request live is a row split (T_SPLIT); any other prefill
  step is a slot pass (T_SLOT, whatever its size: every chip runs the same program); a prefill yields the first token;
- a decode step (T_DECODE) gives every running request one token;
- async scheduling: the next step is decided when the current one is dispatched, before its outputs are back, so the
  requests it prefills are "in flight" for that decision (vLLM marks them is_prefill_chunk);
- when idle the engine wakes WAKE_S after the first arrival and takes everything that arrived by then.

Client (prefix_cache_load/load.py): CONCURRENCY requests in flight, TOTAL in all, PROMPT tokens, MAX_TOKENS out; a
request is sent when its predecessor finishes plus a network delay (seeded jitter).

Policies decide, at each decision point, PREFILL or DECODE:
- base: prefill whenever a request waits (the plugin before TEN-140);
- finish_first: decode while running requests are <= ff_tokens from done (at most ff_tokens steps), then a ff_grace
  wait after they finish (tried first for TEN-140: on the Galaxy it shifted the waves without removing passes);
- gather: prefill only once no request has arrived for quiet_s, holding none longer than gather_max_s (the
  coordinator's ``_gather``, TEN-140);
- ff_gather: both.

Results 2026-11-28 (30 seeds, 32 requests of 17K tokens, 16 out, 2-40 ms network jitter): gather reaches the minimum
pass count at concurrency 4-32 (c8: 254 -> 180 s) at +1-2% for concurrency 1; finish_first ~-6% at c8 and nothing at
c16/c32. Gather is worse than base when arrivals spread over more than quiet_s (2-300 ms jitter with a 30-60 ms
window): keep the window above the spread measured on the Galaxy (the coordinator logs each arrival at debug level).

    python tools/prefill_sim.py --concurrency 1 8 32 --seeds 30
    python tools/prefill_sim.py --policy base gather --net-ms 2 300 --quiet-s 0.1
"""

import argparse
import heapq
import random
import statistics
from dataclasses import dataclass, field

T_SPLIT = 3.9  # s, row split of a 17K prompt (log: 3.4..3.9 s)
T_SLOT = 43.8  # s, slot pass of 17K prompts (log: 42..44 s)
T_DECODE = 0.075  # s per decode step
WAKE_S = 0.002


@dataclass
class Req:
    rid: int
    arrive: float
    out: int = 0  # tokens produced
    prefilled: bool = False
    in_flight: bool = False  # prefill dispatched, output not back
    done_at: float = -1.0


@dataclass
class Sim:
    concurrency: int
    total: int
    max_tokens: int
    policy: str
    seed: int
    net_ms: tuple = (2.0, 40.0)
    ff_tokens: int = 32
    ff_grace: float = 0.25
    quiet_s: float = 0.2  # gather: prefill only after this long without a new arrival
    gather_max_s: float = 0.5  # gather: never hold a waiting request longer than this
    log: list = field(default_factory=list)

    def run(self):
        rng = random.Random(self.seed)
        self.t = 0.0
        self.waiting: list[Req] = []
        self.running: list[Req] = []
        self.sent = 0
        self.arrivals: list[tuple[float, int]] = []  # heap of (time, rid)
        self.splits = self.slots = 0
        self.ff_steps = 0
        self.grace_until = None
        for _ in range(self.concurrency):
            self._send(rng, 0.0)
        finished = 0
        busy_until = 0.0
        pending = None  # the step in flight: (kind, reqs)
        while finished < self.total:
            # admit arrivals up to now
            while self.arrivals and self.arrivals[0][0] <= self.t:
                at, rid = heapq.heappop(self.arrivals)
                self.waiting.append(Req(rid, at))
            if pending is None and not self.waiting and not self.running:
                # idle: wake at the next arrival
                if not self.arrivals:
                    break
                self.t = self.arrivals[0][0] + WAKE_S
                continue
            # decide the next step (async: the previous step's prefill requests are still in flight)
            kind = self._decide()
            if kind == "prefill":
                batch = self.waiting[:]
                self.waiting.clear()
                live = [r for r in self.running]
                if len(batch) == 1 and not live:
                    dur, label = T_SPLIT, "split"
                    self.splits += 1
                else:
                    dur, label = T_SLOT, "slot"
                    self.slots += 1
                for r in batch:
                    r.in_flight = True
                    self.running.append(r)
                self.log.append((round(self.t, 2), label, len(batch)))
            elif kind == "decode":
                batch = [r for r in self.running if r.prefilled and not r.in_flight]
                dur = T_DECODE
            else:  # wait (empty step): advance to the next arrival or a short tick
                nxt = self.arrivals[0][0] if self.arrivals else self.t + 0.01
                self.t = max(self.t + 0.001, min(nxt + WAKE_S, self.t + 0.01))
                continue
            # run the step
            self.t += dur
            if kind == "prefill":
                for r in batch:
                    r.in_flight = False
                    r.prefilled = True
                    r.out = 1
            else:
                for r in batch:
                    r.out += 1
            for r in [r for r in self.running if r.prefilled and r.out >= self.max_tokens]:
                self.running.remove(r)
                r.done_at = self.t
                finished += 1
                self._send(rng, self.t)
        return self.t

    def _send(self, rng, now):
        if self.sent >= self.total:
            return
        delay = rng.uniform(*self.net_ms) / 1000
        heapq.heappush(self.arrivals, (now + delay, self.sent))
        self.sent += 1

    def _decide(self):
        decodable = [r for r in self.running if r.prefilled and not r.in_flight]
        if not self.waiting:
            return "decode" if decodable else "wait"
        if self.policy == "base":
            return "prefill"
        if self.policy in ("gather", "ff_gather"):
            if self.policy == "ff_gather":
                kind = self._ff()
                if kind != "prefill":
                    return kind
            last = max(r.arrive for r in self.waiting)
            first = min(r.arrive for r in self.waiting)
            if self.t - last < self.quiet_s and self.t - first < self.gather_max_s:
                return "decode" if decodable else "wait"
            return "prefill"
        if self.policy == "finish_first":
            return self._ff()
        raise ValueError(self.policy)

    def _ff(self):
        decodable = [r for r in self.running if r.prefilled and not r.in_flight]
        left = [self.max_tokens - r.out for r in self.running]
        near = [n for n in left if 0 < n <= self.ff_tokens]
        if near and self.ff_steps < self.ff_tokens:
            self.ff_steps += 1
            self.grace_until = None
            return "decode" if decodable else "wait"
        if self.ff_steps and not near:
            if self.grace_until is None:
                self.grace_until = self.t + self.ff_grace
            if self.t < self.grace_until:
                return "decode" if decodable else "wait"
        self.ff_steps = 0
        self.grace_until = None
        return "prefill"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--policy", nargs="+", default=["base", "finish_first", "gather", "ff_gather"])
    p.add_argument("--seeds", type=int, default=20)
    p.add_argument("--concurrency", type=int, nargs="+", default=[8])
    p.add_argument("--total", type=int, default=32)
    p.add_argument("--max-tokens", type=int, default=16)
    p.add_argument("--net-ms", type=float, nargs=2, default=[2.0, 40.0], help="client delay range per request")
    p.add_argument("--quiet-s", type=float, default=0.2, help="gather: quiet window")
    p.add_argument("--trace", action="store_true")
    a = p.parse_args()
    for c in a.concurrency:
        for pol in a.policy:
            walls, splits, slots = [], [], []
            for s in range(a.seeds):
                sim = Sim(c, a.total, a.max_tokens, pol, s, net_ms=tuple(a.net_ms), quiet_s=a.quiet_s)
                walls.append(sim.run())
                splits.append(sim.splits)
                slots.append(sim.slots)
                if a.trace and s < 2:
                    print(f"  {pol} c{c} seed {s}: {sim.log}")
            print(
                f"c{c:<3} {pol:14} wall mean {statistics.mean(walls):6.1f} s (min {min(walls):5.1f}, max {max(walls):5.1f})"
                f"  splits {statistics.mean(splits):4.2f}  slot passes {statistics.mean(slots):4.2f}"
            )


if __name__ == "__main__":
    main()
