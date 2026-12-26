"""An in-memory JSONL ASR peer and synthesized mono PCM. No real socket or model."""

import asyncio
from base64 import b64decode
from contextlib import aclosing
from dataclasses import replace
import json
from struct import pack
import unittest

from server.speech.asr import SocketRecognizer, SpeechSettings, join_text
from shared.events import Audio
from tests.server.fakes import Pipe, SCOPE


def packet(seq, sample=300):
    return Audio(SCOPE, seq, seq * 20_000_000, 20_000_000, pack("<h", sample) * 320)


class Service:
    def __init__(self, respond=None):
        self.reader = asyncio.StreamReader()
        self.sent = asyncio.Queue()
        self.respond = respond
        self.messages = []
        self.connections = self.closed = self.waited = 0
        self.start = []
        self.audio = []

    async def connect(self):
        self.connections += 1
        return self.reader, self

    def write(self, line):
        assert line.endswith(b"\n") and line.count(b"\n") == 1
        msg = json.loads(line)
        if msg["op"] == "start":
            assert msg == {"uid": msg["uid"], "op": "start", "mode": "auto"}
            assert msg["uid"] and msg["uid"] not in self.start
            self.start.append(msg["uid"])
            self.audio.append([])
        else:
            assert msg["uid"] == self.start[-1]
            if msg["op"] == "audio":
                assert msg["seq"] == len(self.audio[-1]) + 1
                self.audio[-1].append(b64decode(msg["pcm"], validate=True))
            else:
                assert msg == {"uid": msg["uid"], "op": "end"}
        self.messages.append(msg)
        self.sent.put_nowait(msg)
        if self.respond:
            self.respond(self, msg)

    async def drain(self):
        pass

    def close(self):
        self.closed += 1

    async def wait_closed(self):
        self.waited += 1

    def send(self, kind, **fields):
        reply = {"uid": self.start[-1], "kind": kind, **fields}
        self.reader.feed_data(json.dumps(reply).encode() + b"\n")

    async def expect(self, op):
        event = await asyncio.wait_for(self.sent.get(), 2)
        assert event["op"] == op, event["op"]
        return event


def stream(service, **kwargs):
    return SocketRecognizer(SCOPE, connect=service.connect, settings=SpeechSettings(**kwargs))


async def collect(service, packets, **kwargs):
    source = Pipe()
    source.send(*packets, None)
    async with asyncio.timeout(15):
        return [t async for t in stream(service, **kwargs).recognize(source())]


async def running(case, service, source, **kwargs):
    results = Pipe()
    async def run():
        async with aclosing(stream(service, **kwargs).recognize(source())) as events:
            async for t in events:
                results.send(t)

    job = asyncio.create_task(run())
    async def finish():
        job.cancel()
        await asyncio.gather(job, return_exceptions=True)
    case.addAsyncCleanup(finish)
    await service.expect("start")
    return job, results


class LiveASR(unittest.IsolatedAsyncioTestCase):
    async def test_ready_gate_and_partial_while_next_read_blocks(self):
        source, svc = Pipe(), Service()
        source.send(packet(72))
        job, results = await running(self, svc, source)
        self.assertTrue(svc.sent.empty())
        svc.send("ready")
        await svc.expect("audio")
        svc.send("speech_start", seq=1)
        for kind, rev, text in (("partial", 1, "停"), ("candidate", 2, "停止\n输入")):
            svc.send(kind, rev=rev, text=text, seq=1, voice=1)
            item = await results.get()
            self.assertEqual((item.scope, item.utterance_id, item.kind, item.revision, item.text),
                             (SCOPE, svc.start[0], "draft", rev, text.replace("\n", " ")))
        svc.send("partial", rev=1, text="stale", seq=1)
        svc.send("final", rev=2, text="停止输入", seq=1, voice=1)
        final = await results.get()
        self.assertEqual((final.kind, final.revision, final.text), ("final", 3, "停止输入"))
        source.send(packet(73), None)
        await svc.expect("start")
        svc.send("ready")
        await svc.expect("audio")
        await svc.expect("end")
        svc.send("no_speech", seq=1)
        await asyncio.wait_for(job, 2)
        self.assertTrue(results.queue.empty())
        self.assertEqual((len(svc.start), svc.connections, svc.closed, svc.waited), (2, 1, 1, 1))

    async def test_terminal_consumes_only_acknowledged_prefix(self):
        frames = [packet(i, 500+i) for i in range(10, 16)]
        def respond(svc, message):
            if message["op"] == "start":
                svc.send("ready")
            elif message["op"] == "end":
                count = (2, 1, 3)[len(svc.start)-1]
                svc.send("final", seq=count, voice=count, rev=1, text=str(len(svc.start)))
        svc = Service(respond)
        events = await collect(svc, frames)
        self.assertEqual([t.utterance_id for t in events], svc.start)
        self.assertEqual([t.revision for t in events], [1, 1, 1])
        self.assertEqual(svc.audio, [[p.data for p in frames[i:]] for i in (0, 2, 3)])
        self.assertEqual(svc.connections, 1)

    async def test_silence_marks_end_but_worker_decides_final(self):
        for sample, count in ((185, 15), (184, 17)):
            # -45 dBFS is approximately 184.27 counts at constant amplitude.
            frames = [packet(60, sample)] + [packet(i, 0) for i in range(61, 78)]
            def respond(svc, message):
                if message["op"] == "start":
                    svc.send("ready")
                elif message["op"] == "end":
                    svc.send("no_speech", seq=len(svc.audio[-1]))
            svc = Service(respond)
            self.assertFalse(await collect(svc, frames))
            self.assertEqual(len(svc.audio[0]), count + 1)
            self.assertEqual(sum(svc.audio, []), [p.data for p in frames])
        svc = Service(respond)
        await collect(svc, frames, silence_ms=40, voice_dbfs=-50)
        self.assertEqual([len(a) for a in svc.audio], [3, 15])

    async def test_rollover_replays_only_context_and_keeps_logical_revision(self):
        for first, second, expected in (("打开文件", "文件夹", "打开文件夹"),
                                        ("click save", "save as", "click save as"),
                                        ("press", "escape", "press escape")):
            def respond(svc, msg):
                if msg["op"] == "start":
                    svc.send("ready")
                if msg["op"] == "end":
                    if len(svc.start) == 1:
                        svc.send("final", seq=6, voice=6, rev=3, text=first)
                    else:
                        svc.send("candidate", seq=3, rev=1, text=second)
                        svc.send("final", seq=3, voice=3, rev=2, text=second)
            svc = Service(respond)
            frames = [packet(i, 300+i) for i in range(7)]
            result = await collect(svc, frames, window=6, overlap=2, max_packets=7)
            self.assertEqual(svc.audio, [[p.data for p in frames[:6]], [p.data for p in frames[4:]]])
            self.assertEqual({t.utterance_id for t in result}, {svc.start[0]})
            self.assertEqual([(t.kind, t.revision, t.text) for t in result],
                             [("draft", 3, first), ("draft", 4, expected), ("final", 5, expected)])

    async def test_zero_overlap_at_exact_eof_and_with_real_continuation(self):
        def respond(svc, msg):
            if msg["op"] == "start":
                svc.send("ready")
            if msg["op"] == "end":
                size = len(svc.audio[-1])
                svc.send("final", seq=size, voice=size, rev=1, text="say" if size == 4 else "more")
        for n in (4, 5):
            svc = Service(respond)
            result = await collect(svc, [packet(i) for i in range(n)], window=4, overlap=0)
            self.assertEqual([len(a) for a in svc.audio], [4] if n == 4 else [4, 1])
            self.assertEqual(result[-1].kind, "final")
            self.assertEqual(result[-1].text, "say" if n == 4 else "say more")
            self.assertEqual(len({t.utterance_id for t in result}), 1)

    async def test_default_window_and_32_packet_overlap(self):
        def respond(svc, msg):
            if msg["op"] == "start":
                svc.send("ready")
            if msg["op"] == "end":
                count = len(svc.audio[-1])
                svc.send("final", seq=count, voice=count, text="one" if count == 400 else "two", rev=1)
        frames = [packet(i, i+300) for i in range(403)]
        svc = Service(respond)
        result = await collect(svc, frames)
        self.assertEqual([len(batch) for batch in svc.audio], [400, 35])
        self.assertEqual(svc.audio[1], [p.data for p in frames[368:]])
        self.assertEqual(result[-1].text, "one two")

    async def test_early_service_terminal_does_not_wait_for_capture_or_request_end(self):
        svc, source = Service(), Pipe()
        job, output = await running(self, svc, source)
        svc.send("ready")
        source.send(packet(10, 310), packet(11, 311), packet(12, 312))
        for _ in range(3):
            await svc.expect("audio")
        svc.send("final", seq=1, voice=1, text="open", rev=1)
        self.assertEqual((await output.get()).text, "open")
        await svc.expect("start")
        svc.send("ready")
        source.send(packet(13, 313), None)
        for _ in range(3):
            await svc.expect("audio")
        await svc.expect("end")
        svc.send("final", seq=3, voice=3, text="close", rev=2)
        await asyncio.wait_for(job, 2)
        self.assertEqual((await output.get()).text, "close")
        self.assertEqual(svc.audio[1], [packet(i, 300+i).data for i in range(11, 14)])


class LossAndReceipts(unittest.IsolatedAsyncioTestCase):
    async def test_notify_only_once_for_unrepaired_active_speech(self):
        from server.runtime.audio import DecodedPCM
        def respond(svc, msg):
            if msg["op"] == "start":
                svc.send("ready")
            if msg["op"] == "end":
                svc.send("final", text="hello", seq=len(svc.audio[-1]), rev=2)
        for seqs, damaged in (((1, 2, 3), False), ((1, 3, 6), False), ((1, 5, 10), True)):
            source, status = Pipe(), []
            source.send(*(packet(i) for i in seqs), None)
            speech = DecodedPCM(stream(Service(respond)))
            out = [t.text async for t in speech.recognize(source(), status=status.append)]
            self.assertEqual(out, [] if damaged else ["hello"])
            self.assertEqual(status, ["ready", "incomplete"] if damaged else ["ready"])

    async def test_gap_withdraws_once_and_damage_lasts_through_rollover(self):
        def respond(svc, msg):
            op, i = msg["op"], len(svc.start)
            if op == "start":
                svc.send("ready")
            if op == "audio" and msg["seq"] in (1, 4):
                svc.send("partial", text="stop", rev=msg["seq"])
            if op == "end":
                count = (6, 2, 1)[i-1]
                svc.send("final", text="new" if i == 3 else "damaged", seq=count, voice=count, rev=7)
        svc = Service(respond)
        frames = [packet(i) for i in (71, 72, 77, 78, 82, 83, 84, 85)]
        result = await collect(svc, frames, window=6, overlap=1)
        self.assertEqual([t.kind for t in result], ["draft", "retract", "draft", "final"])
        first, withdraw, following, final = result
        self.assertEqual((withdraw.text, withdraw.utterance_id), ("", first.utterance_id))
        self.assertGreater(withdraw.revision, first.revision)
        self.assertNotEqual(following.utterance_id, first.utterance_id)
        self.assertEqual((following.utterance_id, final.text), (svc.start[2], "new"))

    async def test_gap_threshold_and_first_seq(self):
        def respond(svc, msg):
            if msg["op"] == "start":
                svc.send("ready")
            if msg["op"] == "end":
                svc.send("final", text="valid", seq=len(svc.audio[-1]), rev=1)
        for quiet in (0, 1, 2, 3, 4):
            with self.subTest(quiet=quiet):
                frames = [packet(440)] + [packet(441+i, 0) for i in range(quiet)] + [packet(455)]
                result = await collect(Service(respond), frames)
                self.assertEqual([t.text for t in result], ["valid"] if quiet >= 3 else [])
        result = await collect(Service(respond), [packet(701, 0), packet(705)])
        self.assertEqual(result[0].text, "valid")

    async def test_unconsumed_gap_follows_tail_but_consumed_context_does_not(self):
        def respond(svc, msg):
            if msg["op"] == "start":
                svc.send("ready")
            if msg["op"] == "end":
                if len(svc.start) == 1:
                    svc.send("no_speech", seq=1)
                else:
                    svc.send("final", text="damaged", seq=2, voice=2, rev=1)
        svc = Service(respond)
        result = await collect(svc, [packet(20, 0), packet(21), packet(26)])
        self.assertEqual([len(a) for a in svc.audio], [3, 2])
        self.assertFalse(result)

        def rollover(svc, msg):
            if msg["op"] == "start":
                svc.send("ready")
            if msg["op"] == "end":
                count = len(svc.audio[-1])
                svc.send("final", text="hello" if count == 6 else "again", seq=count,
                         voice=count, rev=1)
        frames = [packet(20)] + [packet(i, 0) for i in (21, 22, 23)] + [packet(i) for i in (30, 31, 32)]
        result = await collect(Service(rollover), frames, window=6, overlap=2)
        self.assertEqual([(t.kind, t.text) for t in result], [("draft", "hello"), ("final", "hello again")])

    async def test_zero_ack_silence_and_repeated_zero_fail_fast(self):
        def empty(svc, msg):
            if msg["op"] == "start":
                svc.send("ready")
            if msg["op"] == "end":
                svc.send("no_speech", seq=0)
        svc = Service(empty)
        self.assertEqual(await collect(svc, []), [])
        self.assertEqual(len(svc.start), 1)
        svc = Service(empty)
        with self.assertRaisesRegex(ConnectionError, "consumed no pending"):
            await collect(svc, [packet(5, 0)])
        self.assertEqual((len(svc.start), svc.closed), (2, 1))

        def recover(svc, msg):
            if len(svc.start) == 2 and msg["op"] == "end":
                svc.send("final", seq=1, text="heard", rev=1)
            else:
                empty(svc, msg)
        result = await collect(Service(recover), [packet(10)])
        self.assertEqual([t.text for t in result], ["heard"])

    async def test_no_speech_withdraws_preview_without_creating_task(self):
        def respond(svc, msg):
            if msg["op"] == "start":
                svc.send("ready")
            if msg["op"] == "audio":
                svc.send("candidate", text="pause", seq=1, rev=5)
            if msg["op"] == "end":
                svc.send("no_speech", seq=1)
        events = await collect(Service(respond), [packet(55, 0)])
        self.assertEqual([(t.kind, t.revision, t.text) for t in events],
                         [("draft", 5, "pause"), ("retract", 6, "")])


class Failures(unittest.IsolatedAsyncioTestCase):
    async def test_gateway_fault_is_classified_without_echoing_raw_error(self):
        for reason in ("PoolTimeout", "private string"):
            def respond(svc, msg):
                if msg["op"] == "start":
                    svc.send("ready")
                elif msg["op"] == "end":
                    svc.send("error", reason=reason)
            with self.assertRaisesRegex(ConnectionError, "gateway failed"):
                await collect(Service(respond), [packet(1)])

    async def test_foreign_uid_cancelled_error_and_invalid_receipt_reject(self):
        for fields in (dict(kind="final", text="bad", rev=1, seq=True),
                       dict(kind="final", text="bad", rev=1, seq=2),
                       dict(kind="final", text="bad", rev=1, seq=-1),
                       dict(kind="final", text="\x00", rev=1, seq=1),
                       dict(kind="final", text="a"*2001, rev=1, seq=1),
                       dict(kind="partial", text="bad", rev=True),
                       dict(kind="no_speech", seq=1, uid="foreign"),
                       dict(kind="error"), dict(kind="cancelled"), dict(kind="ready")):
            with self.subTest(kind=fields["kind"]):
                def respond(svc, msg):
                    if msg["op"] == "start":
                        svc.send("ready")
                    elif msg["op"] == "end":
                        svc.send(**fields)
                svc = Service(respond)
                with self.assertRaises((ValueError, ConnectionError)):
                    await collect(svc, [packet(10)])
                self.assertEqual((svc.closed, svc.waited), (1, 1))

    async def test_scope_packet_geometry_and_sequence(self):
        def respond(svc, msg):
            if msg["op"] == "start":
                svc.send("ready")
        for bad in (replace(packet(20), scope=replace(SCOPE, epoch=100)),
                    replace(packet(20), duration_ns=40_000_000),
                    replace(packet(20), data=b"short"), packet(10), packet(9),
                    replace(packet(20), seq=True)):
            svc = Service(respond)
            with self.assertRaises(ValueError):
                await collect(svc, [packet(10), bad])
            self.assertEqual(svc.audio, [[packet(10).data]])
            self.assertEqual(svc.closed, 1)

    async def test_unconfirmed_rollover_retracts_before_error(self):
        def respond(svc, msg):
            if msg["op"] == "start":
                svc.send("ready")
            if msg["op"] == "end":
                if len(svc.start) == 1:
                    svc.send("final", seq=4, voice=4, rev=1, text="open")
                else:
                    svc.send("no_speech", seq=1)
        svc, source = Service(respond), Pipe()
        source.send(*(packet(i) for i in range(4)), None)
        events = stream(svc, window=4, overlap=1).recognize(source())
        self.assertEqual((await anext(events)).kind, "draft")
        self.assertEqual((await anext(events)).kind, "retract")
        self.assertEqual(svc.closed, 1)
        with self.assertRaisesRegex(ValueError, "unconfirmed"):
            await anext(events)

    async def test_transport_loss_retracts_and_cancels_pending_read(self):
        for mode in ("error", "eof", "invalid"):
            svc = Service()
            stopped = asyncio.Event()
            waiting = asyncio.Event()
            async def audio():
                yield packet(20)
                try:
                    waiting.set()
                    await asyncio.Event().wait()
                finally:
                    stopped.set()
            events = stream(svc).recognize(audio())
            async with aclosing(events), asyncio.timeout(2):
                first = asyncio.create_task(anext(events))
                await svc.expect("start")
                svc.send("ready")
                await svc.expect("audio")
                await waiting.wait()
                svc.send("partial", rev=2, text="hello")
                self.assertEqual((await first).text, "hello")
                if mode == "error":
                    svc.send("error")
                elif mode == "eof":
                    svc.reader.feed_eof()
                else:
                    svc.reader.feed_data(b"not-json\n")
                retract = await anext(events)
                self.assertEqual((retract.kind, retract.revision), ("retract", 3))
                self.assertTrue(stopped.is_set())
                self.assertEqual((svc.closed, svc.waited), (1, 1))
                with self.assertRaises((ConnectionError, ValueError)):
                    await anext(events)

    async def test_cancellation_and_timeout_do_not_leak_reader(self):
        for mode in ("cancel", "idle", "ready", "final", "drain"):
            with self.subTest(mode=mode):
                svc, source = Service(), Pipe()
                if mode == "drain":
                    svc.drain = asyncio.Event().wait
                kwargs = {} if mode == "cancel" else {
                    ("write" if mode == "drain" else mode) + "_timeout": 0.05}
                job, _ = await running(self, svc, source, **kwargs)
                if mode not in ("ready", "drain"):
                    svc.send("ready")
                    source.send(packet(10))
                    await svc.expect("audio")
                    if mode == "final":
                        source.send(None)
                        await svc.expect("end")
                    if mode == "cancel":
                        job.cancel()
                with self.assertRaises(asyncio.CancelledError if mode == "cancel" else TimeoutError):
                    await asyncio.wait_for(job, 2)
                self.assertEqual((svc.closed, svc.waited), (1, 1))
                # A leftover readline task would race this subsequent read.
                svc.reader.feed_data(b"done\n")
                self.assertEqual(await asyncio.wait_for(svc.reader.readline(), 1), b"done\n")

    async def test_connection_timeout_before_input(self):
        async def hang():
            await asyncio.Event().wait()
        recognizer = SocketRecognizer(SCOPE, connect=hang, settings=SpeechSettings(connect_timeout=0.02))
        with self.assertRaises(TimeoutError):
            await anext(recognizer.recognize(Pipe()()))


class Configuration(unittest.TestCase):
    def test_explicit_endpoint_and_bounds(self):
        for invalid in ({}, {"path": ""}, {"path": "a", "connect": Service.connect}):
            with self.assertRaises(ValueError):
                SocketRecognizer(SCOPE, **invalid)
        for kwargs in (dict(voice_dbfs=float("nan")), dict(voice_dbfs=True), dict(voice_dbfs=1),
                       dict(silence_ms=21), dict(silence_ms=0), dict(overlap=-1),
                       dict(overlap=400), dict(window=601), dict(max_packets=False),
                       dict(idle_timeout=float("inf")), dict(ready_timeout=0)):
            with self.assertRaises(ValueError):
                SpeechSettings(**kwargs)

    def test_overlap_respects_word_boundaries_and_intentional_repeats(self):
        for left, right, result in (("turn on", "one light", "turn on one light"),
                                    ("press", "escape", "press escape"),
                                    ("open Save.", "Save as", "open Save as"),
                                    ("go", "go", "go go"),
                                    ("新建文件。", "文件夹", "新建文件夹"),
                                    ("确认", "认真的", "确认 认真的")):
            self.assertEqual(join_text(left, right, SpeechSettings()), result)
        self.assertEqual(join_text("go", "go there", SpeechSettings(overlap=0)), "go go there")
