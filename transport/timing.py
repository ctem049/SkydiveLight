"""One bounded clock sample per second on each authenticated transport.

The metadata RTT measures SCTP, not RTP. Only a matching echo can produce
a clock offset estimate, and its uncertainty includes path asymmetry.
"""
from collections import deque
from struct import Struct
from time import monotonic_ns, perf_counter_ns


class Echo:
    prefix = b"\xffRTC"
    _format = Struct("!4sQQ")
    _period = 1_000_000_000

    def __init__(self, client, clock=None):
        self.client = client
        self.clock = clock or (perf_counter_ns if client else monotonic_ns)
        self.last = None
        self._recent = deque(maxlen=5)
        self.received = {}
        self.samples = {}

    def sample(self, now):
        if self.last is not None and now - self.last < self._period:
            return None
        self.last = now
        self._recent.append(now)
        return self._format.pack(self.prefix, now, 0)

    def receive(self, lane, data):
        if len(data) != self._format.size:
            raise ValueError("invalid timing sample")
        _, origin, remote = self._format.unpack(data)
        now = self.clock()
        if not self.client:
            if remote or now - self.received.get(lane, -self._period) < self._period // 2:
                return None
            self.received[lane] = now
            return self._format.pack(self.prefix, origin, now)
        if (not remote or self.last is None or origin > self.last or now < origin
                or self.last - origin > 4 * self._period
                or origin not in self._recent):
            return None
        if origin <= self.received.get(lane, -1):
            return None
        self.received[lane] = origin
        elapsed = now - origin
        self.samples[lane] = now, elapsed
        return None

    def rtt(self, lane):
        value = self.samples.get(lane)
        if value and self.clock() - value[0] <= 5 * self._period:
            return value[1]
