"""One model call, one ordered desktop submission, regardless of decoding batches."""
import asyncio
from dataclasses import replace
from types import SimpleNamespace
import unittest

from client.input import InputExecutor
from inference.api import StreamPolicy
from inference.models import Model
from inference.models.output import Output
from inference.runtime.result import Accounting
from server.actions.desktop import Desktop
from shared.wire import decode, encode
from tests.engine.public_fixtures import reader, tokens, wire
from tests.engine.test_output import batch
from tests.server.fakes import frame_clock, GRANT, SCOPE, view
from tests.server.test_live import EXTENDED
from tests.windows_input.fakes import Device
from tests.windows_input.test_stream_recovery import RejectB
from tests.server.test_actions import command as js, dispatch, TIMED_PROFILE
from tests.windows_input.test_executor import FULL, SCREEN


class Compound(unittest.IsolatedAsyncioTestCase):
    async def exercise(self, model, key, split):
        cleanup = key is None
        command = "type('abc');" + ("up('ctrl')" if cleanup else f"key('{key}')")
        text = "".join(wire(model, "js", "code", command))
        ids = [99, *tokens(text), 95]
        batches = [ids]
        if split == "token":
            batches = [[n] for n in ids]
        elif split:
            head = [99, *tokens(text[:text.index("abc") + split])]
            self.assertEqual(head, ids[:len(head)])
            batches = [head, ids[len(head):]]

        parsed = ("js", {"code": command})
        parser = Output(reader(model, streams=StreamPolicy(kinds=("type", "say"))), {"js"}, lambda _: parsed,
                        parse_all=lambda _: [parsed])
        desk = Desktop(SCOPE, profile=TIMED_PROFILE, options=replace(EXTENDED, type_paste=True))
        device = RejectB() if cleanup else Device()
        target = InputExecutor(GRANT, device, clock=frame_clock(), options=replace(FULL, type_paste=True, timeline=True))
        target.bind(view(10).source, SCREEN)
        accounting = Accounting("req", 10, SimpleNamespace(sampling=None))
        streamed = False
        try:
            if cleanup:
                press, = dispatch(desk, js("down('Ctrl')"))
                target.submit(decode(encode(press)))
                desk.record(await asyncio.wait_for(anext(target.receipts()), 1))
                self.assertTrue(desk.held)
            for i, ids in enumerate(batches):
                for event in parser.feed(batch(ids, finish="stop" if i + 1 == len(batches) else None)):
                    accounting.publish(event)
                    action, = dispatch(desk, event)
                    target.submit(decode(encode(action)))
                    if event.phase == "delta":
                        streamed = True
                        async with asyncio.timeout(1):
                            while ('text', 'a') not in device.events:
                                await asyncio.sleep(.001)
            parser.reconcile("req", accounting.published)
            self.assertEqual(accounting.committed, ["req/0"])
            self.assertEqual(streamed, bool(split))
            result = await asyncio.wait_for(anext(target.receipts()), 2)
            desk.record(result)
            if cleanup:
                self.assertEqual((result.status, result.total), ("partial", 2))
                self.assertFalse(desk.held)
                self.assertFalse(target.held)
                follow = replace(js("key('s')"), call_id="after")
                action, = dispatch(desk, follow)
                target.submit(action)
                desk.record(await asyncio.wait_for(anext(target.receipts()), 1))
                self.assertEqual(device.events, [("down", "Control_L"), ("text", "a"),
                                                 ("up", "Control_L"), ("down", "s"), ("up", "s")])
                return
            self.assertEqual((result.status, result.total, result.confirmed),
                             ("completed", 2, 2), result)
            self.assertEqual(device.events, [("text", c) for c in "abc"] +
                             [("down", key), ("up", key)])
            self.assertFalse(desk.pending)
        finally:
            await target.aclose()

    async def test_refusal_before_control_release_matches_split(self):
        for model in Model:
            for split in (0, 1):
                with self.subTest(model=model, split=split):
                    await self.exercise(model, None, split)

    async def test_whole_and_split_call(self):
        for model in Model:
            for key in ("Return", "Tab"):
                for split in (0, 1, 3, "token"):
                    with self.subTest(model=model, key=key, split=split):
                        await self.exercise(model, key, split)
