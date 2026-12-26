"""Queue cancellation through the real action protocols, using only synthetic devices."""
import asyncio
from dataclasses import replace
from importlib.util import find_spec
import os
import unittest

from tests.server.fakes import frame_clock
from client.input import InputExecutor
from client.platform.windows.session import WindowsBackend
from client.session.offer import desktop_offer
from deployment.live import Endpoint
from inference.models import Model
from server.actions.channels import Capacity, Channels
from server.actions.desktop import Desktop
from shared.events import Control
from shared.protocol.desktop import WINDOWS
from shared.protocol.failures import HandshakeRejected
from shared.wire import decode, encode
from tests.server.test_actions import command
from tests.server.test_live import Run, until
from tests.windows_input.test_stream import Slow, click, packet
from transport import signaling
from .test_deployment import SETTINGS, assemble
from .test_timed_actions import (EXTENDED, GRANT, PROFILE, SCREEN, SCOPE, TIMED,
                                 Device, commands, fragment, view)


def clear(cid="clear"):
    return replace(command(""), call_id=cid, name="clear_queue", arguments_json="{}")


def fence(n):
    return replace(packet(n), name="clear_queue")


class Contract(unittest.TestCase):
    def test_negotiated_for_both_models_and_languages_only_with_input(self):
        self.assertIn("clear_queue", WindowsBackend(None).capabilities().features)
        for model in Model:
            for profile in (PROFILE, WINDOWS):
                device = replace(TIMED, timeline=profile.timeline)
                for enabled, grant in ((False, GRANT), (True, GRANT), (True, replace(GRANT, input=False))):
                    offer = replace(desktop_offer(grant, SCREEN, device, profile=profile),
                                    clear_queue=enabled)
                    endpoint = Endpoint.from_offer(decode(encode(offer)), scale="1/2")
                    h = assemble(replace(SETTINGS, model=model), endpoint, grant=grant).harness
                    names = [tool["function"]["name"] for tool in h.tools]
                    self.assertEqual("clear_queue" in names, enabled and grant.input)
                    self.assertEqual("clear_queue" in h.memory.instruction, enabled and grant.input)
                    self.assertNotIn("clear_queue", h.memory.options.stream_names)
                    self.assertEqual(len(list(commands(h.actions, clear()))), int(enabled and grant.input))
                    if enabled:
                        self.assertIn(b"clear_queue", encode(offer))
                    else:
                        self.assertNotIn(b"clear_queue", encode(offer))

    def test_no_delta_argument_or_repeated_clear(self):
        desk = Desktop(SCOPE, options=EXTENDED, profile=PROFILE, clear_queue=True)
        for event in (replace(clear("partial"), phase="delta"), replace(clear("extra"), arguments_json='{"x":1}')):
            self.assertFalse(list(commands(desk, event)))
        self.assertEqual(len(list(commands(desk, clear()))), 1)
        self.assertFalse(list(commands(desk, clear())))

    def test_full_server_lane_cancels_only_older_unsent_input(self):
        desk = Desktop(SCOPE, options=EXTENDED, profile=PROFILE, clear_queue=True)
        lanes = Channels(Capacity(inputs=1), desk)
        old, = commands(desk, fragment("down('w')"))
        caption, = commands(desk, fragment("say('ok')", "caption"))
        lanes.put_nowait((0, old))
        lanes.put_nowait((0, caption))
        self.assertTrue(lanes.input.full())
        stop, = desk.plan(clear(), view(10), GRANT, 0, input_full=True)
        lanes.put_nowait((0, stop))
        self.assertEqual(lanes.input.pop()[1], stop)
        self.assertEqual(lanes.overlay.pop()[1], caption)
        self.assertNotIn(old.action_id, desk.pending)
        self.assertIn("queue cleared by model", desk.feedback(view(11)))


class Worker(unittest.IsolatedAsyncioTestCase):
    async def test_live_harness_publishes_one_clear_ticket_and_preserves_next_command(self):
        for model in ("qwen4", "deepseek"):
            for profile, name, args in ((PROFILE, "js", fragment("key('e')").arguments_json),
                                        (WINDOWS, "js", command("key('e')").arguments_json)):
                with self.subTest(model=model, profile=profile):
                    run = Run(self, model, protocol=None, profile=profile, clear_queue=True)
                    turn = await run.start()
                    turn.emit(0, "before", name, args=args)
                    turn.emit(0, "fence", "clear_queue", args="{}")
                    turn.emit(0, "after", name, args=args)
                    turn.end()
                    await until(lambda: bool(run.h.results))
                    self.assertEqual([r["content"] for r in run.h.tool_results], ["", "", ""])
                    self.assertEqual((await run.command()).name, "clear_queue")
                    self.assertEqual((await run.command()).action_id, "op/3")
                    self.assertTrue(run.h.commands.empty())

    def connect(self, device=None, *, enabled=True, **kwargs):
        self.device = device or Device()
        self.desk = Desktop(SCOPE, options=EXTENDED, profile=PROFILE, clear_queue=True)
        self.executor = InputExecutor(GRANT, self.device, clock=frame_clock(), options=TIMED, clear_queue=enabled, **kwargs)
        self.addAsyncCleanup(self.executor.aclose)
        self.executor.bind(view(10).source, SCREEN)
        self.out = self.executor.receipts()

    def send(self, event):
        action, = commands(self.desk, event)
        self.desk.dispatched(action)
        self.executor.submit(decode(encode(action)))
        return action

    async def read(self, count=1):
        results = {}
        for _ in range(count):
            receipt = decode(encode(await asyncio.wait_for(anext(self.out), 2)))
            self.desk.record(receipt)
            self.assertNotIn(receipt.action_id, results)
            results[receipt.action_id] = receipt
        return results

    async def test_full_queue_long_timer_new_press_and_delayed_duplicate(self):
        self.connect(capacity=2)
        key = self.send(fragment("key('d',10000)", "key"))
        await until(lambda: "d" in self.executor.held)
        timer = self.send(fragment("delay(9000)", "timer"))
        stop = self.send(clear())
        result = await self.read(3)
        self.assertEqual(result[key.action_id].status, "partial")
        self.assertEqual(result[timer.action_id].status, "cancelled")
        self.assertTrue(result[stop.action_id].all_holds_released)
        self.assertEqual(result[stop.action_id].status, "completed")
        self.assertEqual(self.device.events, [("down", "d"), ("up", "d")])
        self.assertFalse(self.desk.held or self.executor.held)
        self.assertIn("clear_queue completed", self.desk.feedback(view(11)))
        new = self.send(fragment("down('a')", "new"))
        self.assertEqual((await self.read())[new.action_id].status, "completed")
        self.executor.submit(stop)
        self.assertEqual((await self.read())[stop.action_id], result[stop.action_id])
        self.assertEqual(self.executor.held, {"a"})
        self.assertEqual(self.executor.generation, 0)

    @unittest.skipUnless(os.getenv("SKYDIVELIGHT_RTC_LIBRARY") and
                         all(find_spec(k) for k in ("cryptography", "numpy", "av")),
                         "requires isolated RTC and test certificates")
    async def test_negotiated_rtc_cancels_inflight_timer_then_accepts_new_action(self):
        from tests.rtc.loopback import loopback
        self.connect()
        offer = replace(desktop_offer(GRANT, SCREEN, TIMED, profile=PROFILE), clear_queue=True)
        async with loopback(offer, protocols=signaling.SINGLE_PROTOCOLS) as (client, peer), asyncio.timeout(5):
            incoming, reports = client.commands(), peer.events()

            async def forward(event):
                action, = commands(self.desk, event)
                self.desk.dispatched(action)
                await peer.dispatch(action)
                self.executor.submit(await anext(incoming))
                return action.action_id

            key = await forward(fragment("key('d',10000)", "hold"))
            await until(lambda: "d" in self.executor.held)
            stop = await forward(clear())
            next_key = await forward(fragment("down('a')", "after"))
            results = {}
            for _ in range(3):
                await client.report(await anext(self.out))
                receipt = await anext(reports)
                self.desk.record(receipt)
                results[receipt.action_id] = receipt.status
            self.assertEqual(results, {key: "partial", stop: "completed", next_key: "completed"})
            self.assertEqual(self.device.events, [("down", "d"), ("up", "d"), ("down", "a")])

    async def test_drag_releases_button_without_finishing_path(self):
        self.connect()
        drag = self.send(fragment("drag(10,20,90,40,5000)"))
        await until(lambda: 1 in self.executor.held)
        stop = self.send(clear())
        result = await self.read(2)
        self.assertEqual(result[drag.action_id].status, "partial")
        self.assertTrue(result[stop.action_id].all_holds_released)
        self.assertEqual(self.device.events[-1], ("up", 1))
        self.assertEqual(self.device.events.count(("up", 1)), 1)
        self.assertFalse(self.executor.held)

    async def test_inflight_text_old_waiting_click_and_new_input(self):
        slow = Slow()
        self.connect(slow, capacity=2)
        self.addCleanup(slow.resume.set)
        self.executor.submit(packet(1, "begin", text="abc"))
        self.assertTrue(await asyncio.to_thread(slow.entered.wait, 1))
        self.executor.submit(click(2))
        self.executor.submit(fence(3))
        self.executor.submit(fence(3))
        self.executor.submit(click(4))
        slow.resume.set()
        results = await self.read(4)
        self.assertIn(results["op/1"].status, ("partial", "unknown"))
        self.assertEqual(results["op/2"].status, "cancelled")
        self.assertEqual(results["op/3"].status, "completed")
        self.assertEqual(results["op/4"].status, "completed")
        self.assertEqual(slow.events, [("text", "a"), ("down", 1), ("up", 1)])

    async def test_idle_stream_and_late_suffix(self):
        self.connect()
        self.executor.submit(packet(1, "begin", text="a"))
        await until(lambda: bool(self.device.events))
        self.executor.submit(fence(2))
        results = await self.read(2)
        self.assertEqual(results["op/1"].status, "partial")
        self.assertTrue(results["op/2"].all_holds_released)
        self.executor.submit(packet(1, "commit", 1, text="b"))
        self.assertEqual((await self.read())["op/1"].status, "unknown")
        self.assertEqual(self.device.events, [("text", "a")])

    async def test_real_release_failure_is_not_success(self):
        self.connect()
        self.send(fragment("mouseDown('left')"))
        await self.read()
        def fail(_):
            raise OSError("synthetic failure")
        self.device.up = fail
        stop = self.send(clear())
        result = (await self.read())[stop.action_id]
        self.assertEqual(result.status, "unknown")
        self.assertFalse(result.all_holds_released)
        self.assertTrue(self.executor.cleanup_failed)

    async def test_wrong_authority_or_payload_cannot_stop_input(self):
        self.connect()
        self.send(fragment("down('s')"))
        await self.read()
        for action in (replace(fence(2), generation=1), replace(fence(3), arguments_json='{"x":1}'),
                       replace(fence(4), phase="append"), replace(fence(5), action_id="legacy")):
            self.executor.submit(action)
            self.assertEqual((await self.read())[action.action_id].status, "not_sent")
            self.assertEqual(self.executor.held, {"s"})
        self.executor.stop(Control(SCOPE, 1, "pause"))
        await until(lambda: not self.executor.held)
        self.executor.submit(replace(fence(6), generation=1))
        self.assertEqual((await self.read())["op/6"].status, "not_sent")

    async def test_old_connection_rejects_unknown_control(self):
        self.connect(enabled=False)
        self.executor.submit(fence(1))
        self.assertEqual((await self.read())["op/1"].status, "not_sent")
