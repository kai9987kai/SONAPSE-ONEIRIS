"""Bounded asynchronous transport for experimental lesion and delay protocols."""

from dataclasses import dataclass
from heapq import heappush, heappop
import numpy as np
from .model import ROLES


@dataclass(frozen=True)
class Packet:
    source: str
    destination: str
    kind: str
    payload: tuple
    timestamp: int
    delay: int = 0
    ttl: int = 32
    confidence: float = 1.0
    provenance: tuple = ()

    @property
    def bytes(self):
        return 4 * len(self.payload)


class Bus:
    kinds = {
        "scalar",
        "spike",
        "dense",
        "sparse",
        "anchor",
        "pulse",
        "confidence",
        "modulation",
        "graft",
        "context",
    }

    def __init__(self, capacity=256):
        if not 1 <= capacity <= 65536:
            raise ValueError("invalid queue capacity")
        self.capacity = capacity
        self.queue = []
        self.serial = self.bytes = self.expired = 0
        self.now = 0

    def send(self, p):
        if (
            p.source not in ROLES
            or p.destination not in ROLES
            or p.kind not in self.kinds
        ):
            raise ValueError("invalid packet endpoints or type")
        if len(self.queue) >= self.capacity:
            raise BufferError("queue full")
        if not (
            self.now <= p.timestamp
            and 0 <= p.delay <= 4096
            and 0 <= p.ttl <= 4096
            and 0 <= p.confidence <= 1
        ):
            raise ValueError("invalid packet timing or confidence")
        a = np.asarray(p.payload, dtype=float)
        if a.ndim != 1 or not 1 <= a.size <= 4096 or not np.isfinite(a).all():
            raise ValueError("invalid payload")
        heappush(self.queue, (p.timestamp + p.delay, self.serial, p))
        self.serial += 1
        self.bytes += p.bytes

    def receive(self, tick):
        if tick < self.now:
            raise ValueError("time reversal")
        self.now = tick
        out = []
        while self.queue and self.queue[0][0] <= tick:
            _, _, p = heappop(self.queue)
            if p.timestamp + p.ttl < tick:
                self.expired += 1
            else:
                out.append(p)
        return out
