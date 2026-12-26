"""Two tool syntaxes through the real decoder, wire, worker and fake device."""
import asyncio
from dataclasses import replace
import json
from types import SimpleNamespace
import unittest

from client.input import InputExecutor, Refused
from client.input.geometry import DisplayMap, MappedBinding
from client.input.contract import Binding, decode as decode_action
from client.session.offer import desktop_offer
from deployment.client import client_options
from deployment.server import permits
from deployment.live import Endpoint
from tests.integration.test_deployment import assemble
from inference.models import Model
from inference.models.output import Output
from inference.runtime.result import Accounting
from server.actions.desktop import Desktop
from server.harness.guidance import instruction_for
from shared.events import Control
from shared.protocol.desktop import DesktopProfile
from shared.wire import encode, decode
from tests.engine.public_fixtures import reader, tokens, wire
from tests.engine.test_output import batch
from tests.server.fakes import frame_clock, GRANT, SCOPE, view
from tests.server.test_live import EXTENDED, Run, until
from tests.server.test_actions import command
from tests.windows_input.fakes import Device
from tests.windows_input.test_executor import FULL, SCREEN


PROFILE = DesktopProfile("windows", "desktop", "short_js", True)
TIMED = replace(FULL, timeline=True)


def fragment(code, cid="call"):
    return replace(command(""), name="js", call_id=cid, arguments_json=json.dumps({"code": code}))


def commands(desk, event):
    for part in desk.routes(event, view(10), GRANT):
        yield from desk.plan(part, view(10), GRANT, 0)


class ClickEvidence(unittest.IsolatedAsyncioTestCase):
    async def test_partial_click_during_completed_key_is_not_a_hit(self):
        from tests.integration.desktop_fixture import Recorder
        from shared.events import Receipt

        device = Recorder(SCREEN[0])
        target = InputExecutor(GRANT, device, clock=frame_clock(), options=TIMED, report_progress=True,
                               observe=lambda event: None)
        self.addAsyncCleanup(target.aclose)
        target.bind(view(10).source, SCREEN)
        desk = Desktop(SCOPE, options=EXTENDED, profile=PROFILE)

        def send(code, cid):
            action, = commands(desk, fragment(code, cid))
            target.submit(action)
            return action.action_id

        key = send("key('w',160)", "1")
        click = send("click(80,100,{hold:400})", "2")
        reports = []
        async with asyncio.timeout(2):
            async for item in target.receipts():
                if isinstance(item, Receipt):
                    reports.append(item)
                    if item.action_id == key:
                        release = send("mouseUp('left')", "3")
                    if len(reports) == 3:
                        break
        self.assertEqual([(r.action_id, r.status) for r in reports],
                         [(key, "completed"), (click, "partial"), (release, "completed")])
        self.assertEqual(device.hits, {(SCOPE, 0, click)})
        self.assertFalse(device.confirmed(reports))


class Timeline(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.desk = Desktop(SCOPE, options=EXTENDED, profile=PROFILE)
        self.device = Device()
        self.target = InputExecutor(GRANT, self.device, clock=frame_clock(), options=TIMED)
        self.addAsyncCleanup(self.target.aclose)
        self.target.bind(view(10).source, SCREEN)
        self.out = self.target.receipts()

    def send(self, event):
        items = list(commands(self.desk, event))
        for item in items:
            self.target.submit(decode(encode(item)))
        return items

    async def result(self):
        r = await asyncio.wait_for(anext(self.out), 1)
        self.desk.record(r)
        return r

    async def pressed(self, key):
        async with asyncio.timeout(1):
            while key not in self.target.held:
                await asyncio.sleep(.001)

    async def test_two_envelopes_stream_without_replay(self):
        for model in Model:
            # Reuse the device and monotonically increasing IDs across the two parsers.
            self.desk.finish("req")
            self.device.events.clear()
            code = "type('abc'); key('enter')"
            text = "".join(wire(model, "js", "code", code))
            ids = [99, *tokens(text), 95]
            head = [99, *tokens(text[:text.index("abc")+1])]
            parsed = ("js", {"code": code})
            parser = Output(reader(model), {"js"}, lambda _: parsed, parse_all=lambda _: [parsed])
            accounting = Accounting("req", 10, SimpleNamespace(sampling=None))
            count = 0
            for i, chunk in enumerate((head, ids[len(head):])):
                for event in parser.feed(batch(chunk, finish="stop" if i else None)):
                    accounting.publish(event)
                    for item in self.send(event):
                        self.assertNotIn("key(", item.arguments_json)
                        count += item.phase in ("single", "commit")
                if not i:
                    async with asyncio.timeout(1):
                        while not self.device.events:
                            await asyncio.sleep(.001)
                    self.assertEqual(self.device.events, [("text", "a")])
            parser.reconcile("req", accounting.published)
            self.assertEqual(accounting.committed, ["req/0"])
            self.assertEqual(count, 1)
            for _ in range(count):
                result = await self.result()
                self.assertEqual(result.status, "completed", result)
            self.assertEqual(self.device.events, [("text", c) for c in "abc"] +
                             [("down", "Return"), ("up", "Return")])

    async def test_timed_overlap_and_cancel(self):
        self.send(fragment("key('w',2000); key('space',1500,{at:25})"))
        await self.pressed("space")
        self.assertEqual(self.target.held, {"w", "space"})
        self.target.stop(Control(SCOPE, 1, "pause"))
        self.assertEqual((await self.result()).status, "partial")
        self.assertFalse(self.target.held)
        self.assertEqual(self.device.events[-2:], [("up", "space"), ("up", "w")])

    async def test_early_release_never_releases_the_next_owner(self):
        self.send(fragment("key('w',2000)"))
        await self.pressed("w")
        self.send(fragment("up('w')", "2"))
        self.assertEqual((await self.result()).status, "partial")
        self.assertEqual((await self.result()).status, "completed")
        self.send(fragment("down('w')", "3"))
        self.assertEqual((await self.result()).status, "completed")
        self.assertEqual(self.target.held, {"w"})
        self.send(fragment("release()", "4"))
        self.assertEqual((await self.result()).status, "completed")
        self.assertFalse(self.target.held)
        self.assertEqual(self.device.events, [("down", "w"), ("up", "w")] * 2)

    async def test_coordinate_mapping_bounded_grammar_and_wire(self):
        self.assertEqual([s["function"]["name"] for s in self.desk.declarations(GRANT)], ["js"])
        for bad in ("key('w'); eval('foo')", "wait();key('a')", "release();down('w')",
                    "move(-1,5)", "key('cmd+s')", "key('F8')", "key('x',true)",
                    "key('x',{repeat:100})", "click(4,2);type(5)"):
            with self.subTest(code=bad), self.assertRaises(ValueError):
                list(commands(self.desk, fragment(bad)))
        item, = self.send(fragment("click(10,10);scroll(12,12,0,1)"))
        self.assertEqual((await self.result()).status, "completed")
        self.assertEqual(self.device.events, [("move", -492, -170), ("down", 1), ("up", 1),
                                               ("move", -488, -164), ("scroll", "up")])
        binding = Binding.make(view(10).source, SCREEN)
        with self.assertRaises(ValueError):
            decode_action(item, binding, FULL)
        payload = json.loads(item.arguments_json)
        payload["motions"][0]["points"] = [[512, 1]]
        with self.assertRaises(ValueError):
            decode_action(replace(item, arguments_json=json.dumps(payload)), binding, TIMED)

    def test_input_configuration_has_one_source_of_truth(self):
        options, local = client_options({"client": {}})
        self.assertTrue(options.timeline)
        self.assertEqual(options.type_paste, local.type_paste)
        options, local = client_options({"client": {"action_protocol": "short_js"},
                                         "input": {"game_mode": True}})
        self.assertTrue(options.timeline and options.mouse_holds and local.game_mode)
        with self.assertRaises(ValueError):
            client_options({"client": {"action_protocol": "legacy"}, "input": {"timeline": True}})
        with self.assertRaises(ValueError):
            client_options({"client": {}, "input": {"platform": "macos"}})

    def test_js_is_available_without_server_flags(self):
        offer = desktop_offer(GRANT, SCREEN, TIMED, profile=PROFILE)
        cfg = dict(allow_input=True, allow_overlay=True, asr_socket="fake")
        live = assemble(endpoint=Endpoint.from_offer(decode(encode(offer)), scale="1/2"))
        self.assertEqual(live.harness.memory.options.stream_names, ("js",))
        self.assertEqual([t["function"]["name"] for t in live.harness.tools], ["js"])
        self.assertTrue(permits(cfg, {"client"}, "client", offer))
        self.assertTrue(permits(dict(cfg, action_protocols=["short_js"]), {"client"}, "client",
                                decode(encode(offer))))
        with self.assertRaises(ValueError):
            desktop_offer(GRANT, SCREEN, FULL, profile=PROFILE)

    async def test_short_js_with_and_without_timeline(self):
        for platform in ("windows", "macos"):
            for model in ("qwen4", "deepseek"):
                for timed in (True, False):
                    with self.subTest(platform=platform, model=model, timed=timed):
                        profile = DesktopProfile(platform, "desktop", "short_js", timed)
                        run = Run(self, model, protocol=None, profile=profile)
                        prompt = instruction_for(GRANT, run.actions, "en")
                        self.assertEqual("ctrl+Escape" in prompt, platform == "windows")
                        ctrl = profile.primary_modifier
                        key = "Control_L" if ctrl == "ctrl" else "Command_L"
                        turn = await run.start()
                        turn.emit(0, "c", "js", args=fragment(f"key('{ctrl}+c')").arguments_json)
                        event = await run.command()
                        turn.end()
                        await until(lambda: bool(run.h.results))
                        self.assertEqual(len(run.h.tool_results), 1)
                        self.assertEqual(event.basis.frame, view(10).source)
                        device = Device()
                        options = replace(FULL, platform=platform, timeline=timed)
                        target = InputExecutor(GRANT, device, clock=frame_clock(), options=options)
                        try:
                            target.bind(view(10).source, SCREEN)
                            target.submit(decode(encode(event)))
                            r = await asyncio.wait_for(anext(target.receipts()), 1)
                            self.assertEqual(r.status, "completed")
                            run.actions.record(r)
                            self.assertFalse(run.actions.pending)
                            self.assertEqual(device.events, [("down", key), ("down", "c"),
                                                             ("up", "c"), ("up", key)])
                        finally:
                            await target.aclose()

    async def test_one_cli_ticket_for_mixed_program_and_wait(self):
        for model in ("qwen4", "deepseek"):
            run = Run(self, model, protocol=None, profile=PROFILE)
            turn = await run.start()
            turn.emit(0, "a", "js", args=fragment("wait()").arguments_json)
            turn.emit(0, "b", "js", args=fragment("key('space',90);say('ok')").arguments_json)
            self.assertEqual((await run.command()).name, "timeline")
            self.assertEqual((await run.command()).kind, "caption")
            turn.end()
            await until(lambda: bool(run.h.results))
            self.assertEqual(len(run.h.tool_results), 2)
            self.assertEqual([r["content"] for r in run.h.tool_results], ["", ""])
            self.assertEqual(len(run.actions.pending), 1)
            self.assertTrue(run.h.commands.empty())

    async def test_rejected_commit_closes_prefix_before_next_tool(self):
        run = Run(self, protocol=None, profile=PROFILE)
        turn = await run.start()
        turn.emit(0, "a", "js", phase="delta", text="x", args=None, stream="type")
        first = await run.command()
        self.assertEqual(first.phase, "begin")
        turn.emit(0, "a", "js", args=fragment("type('x'); bad(3)").arguments_json,
                  stream="type", offset=1)
        cut = await run.command()
        self.assertEqual((cut.phase, cut.action_id), ("cut", first.action_id))
        turn.emit(0, "b", "js", args=fragment("key('x')").arguments_json)
        self.assertEqual((await run.command()).name, "timeline")
        turn.end()
        await until(lambda: bool(run.h.results))
        self.assertIn("Do not repeat", run.h.tool_results[0]["content"])

    async def test_do_not_execute_return_after_rejected_text(self):
        def write(char):
            if char == "b":
                raise Refused
            self.device.events.append(("text", char))

        self.device.text = write
        self.send(fragment("type('ab'); key('enter')"))
        result = await self.result()
        self.assertIn(result.status, ("partial", "failed"))
        self.assertEqual(result.total, 2)
        self.assertEqual(self.device.events, [("text", "a")])

    async def test_focus_change_after_streamed_text_stops_suffix(self):
        first = replace(fragment(""), phase="delta", stream="type", text="x", arguments_json=None)
        self.send(first)
        await until(lambda: self.device.events)
        self.device.focus = object()
        self.send(replace(fragment("type('x'); key('Return')"), stream="type", offset=1))
        result = await self.result()
        self.assertEqual((result.status, result.confirmed, result.total), ("partial", 1, 2))
        self.assertEqual(self.device.events, [("text", "x")])

    def test_shared_grammar_and_ink(self):
        for i, code in enumerate(("key('ctrl+s')", "key('A',50,{repeat:3,interval:30})",
                                  "mouseDown('left');mouseUp('left')", "moveBy(4,-2)",
                                  "click(1,2,{hold:120})", "drag(2,1,3,4,300,{path:[[8,5]]})",
                                  "delay(12);scroll(0,0,1,-1)", "key('KP_Enter')", "key('ArrowLeft')")):
            event, = commands(self.desk, fragment(code, str(i)))
            self.assertEqual(event.name, "timeline")
            decode_action(event, Binding.make(view(10).source, SCREEN), TIMED)
        ink, = commands(self.desk, fragment("annotate({shape:'arrow',points:[[2,5],[7,8]]})"))
        self.assertEqual(ink.kind, "ink")
        self.assertEqual(json.loads(ink.payload_json)["points"], [[4, 15], [14, 24]])

    def test_model_cut_only_closes_text(self):
        from inference.models.qwen4.parser import SYNTAX as qw
        from inference.models.deepseek.parser import SYNTAX as ds
        for fmt, head in [(qw, "<function=js>\n<parameter=code>"),
                          (ds, '<｜DSML｜ invoke name="js"><｜DSML｜ parameter name="code" string="true">')]:
            for kind in ("type", "say"):
                raw = head + kind + "('中文"
                item = fmt.prefix(raw, preview=True)
                self.assertEqual((item.name, item.stream, item.value), ("js", kind, "中文"))
                for tail, closure in [("", "')"), ("'", ")"), ("')", "")]:
                    self.assertEqual(fmt.stream_end(raw + tail)[1],
                                     closure + fmt.end_parameter + fmt.end_call + fmt.close)
                self.assertIsNone(fmt.stream_end(raw + "\\"))
                self.assertIsNone(fmt.stream_end(raw + "');click(10,"))
            self.assertIsNone(fmt.stream_end(head + "move(1,2"))
            self.assertIsNone(fmt.prefix(head + "down('w"))

    def test_retina_and_mixed_scale_are_local_to_the_observed_layout(self):
        source = ((-256, 0, 0, 768), (0, 0, 256, 768))
        left = DisplayMap(source[0], (-128, 0, 0, 384))
        right = DisplayMap(source[1], (0, 0, 256, 768))
        bound = MappedBinding.from_displays(view(10).source, source, (right, left))
        self.assertEqual(bound.point(0, 0), (-128, 0))
        self.assertEqual(bound.point(255, 767), (-1, 383))
        self.assertEqual(bound.point(257, 330), (1, 330))
        self.assertEqual(bound.relative((-2, 15), (7, 0)), (3, 30))
        with self.assertRaises(ValueError):
            MappedBinding.from_displays(view(10).source, source, (left, left))
        desk = Desktop(SCOPE, options=EXTENDED, profile=replace(PROFILE, platform="macos"))
        event, = commands(desk, fragment("key('cmd+s'); click(10,10)"))
        step, = decode_action(event, bound, replace(TIMED, platform="macos"))
        key, click = step.motions
        self.assertEqual(key.keys, ("Command_L", "s"))
        self.assertEqual(click.points, ((-118, 15),))
        with self.assertRaises(ValueError):
            decode_action(event, bound, TIMED)
