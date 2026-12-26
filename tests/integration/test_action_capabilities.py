"""Use the same authenticated capabilities for prompts, compilation and local validation."""
from dataclasses import replace
import json
import unittest

from client.input.contract import Binding, decode
from client.session.offer import desktop_offer
from deployment.client import client_options
from deployment.live import Endpoint, build
from inference.api import StreamPolicy
from inference.models import Model
from server.actions.catalog import FRONTENDS
from server.actions.desktop import Desktop
from tests.standalone_tools import Structured
from server.codex.transport import CLI
from server.harness.guidance import instruction_for
from shared import wire
from shared.actions import ActionPlan
from shared.actions.dialects import DIALECTS
from shared.protocol.desktop import DesktopProfile, DesktopOffer, WINDOWS
from tests.server.fakes import GRANT, SCOPE, MockEngine, view
from .test_deployment import ENDPOINT, SETTINGS, assemble, decode_rgb
from .test_timed_actions import EXTENDED, PROFILE, SCREEN, TIMED, commands, fragment


class Capabilities(unittest.TestCase):
    def test_only_ordered_clients_and_engines_get_statement_deltas(self):
        new = wire.decode(wire.encode(desktop_offer(GRANT, SCREEN, TIMED, profile=PROFILE)))
        self.assertIsInstance(new, DesktopOffer)
        untimed = replace(new, profile=replace(new.profile, timeline=False))
        for model in Model:
            for offer in (new, untimed):
                for supports in (True, False):
                    engine = MockEngine(model.value)
                    engine.capabilities = replace(engine.capabilities, stream_actions=supports)
                    endpoint = Endpoint.from_offer(offer, scale="1/2")
                    h = assemble(replace(SETTINGS, model=model), endpoint, engine=engine).harness
                    js, = h.tools
                    self.assertEqual(js["function"]["name"], "js")
                    hint = js["function"]["description"]
                    self.assertEqual("group(() =>" in hint, offer.profile.timeline)
                    self.assertIn("Failed input stops later inputs", hint)
                    self.assertIn("closing parenthesis", js["function"]["parameters"]["properties"]["code"]["description"])
                    kinds = set(h.memory.options.stream_kinds)
                    self.assertEqual("action" in kinds, supports)
                    self.assertTrue({"type", "say"} <= kinds)

    def test_macos_wait_guidance_matches_the_literal_parser(self):
        mac = Desktop(SCOPE, profile=replace(PROFILE, platform="macos"), options=EXTENDED)
        rule = "末尾附加一次无参数的 wait()"
        self.assertIn(rule, instruction_for(GRANT, mac, "zh"))
        self.assertNotIn(rule, instruction_for(replace(GRANT, input=False), mac, "zh"))
        self.assertNotIn(rule, instruction_for(GRANT, mac, "en"))
        windows = Desktop(SCOPE, profile=PROFILE, options=EXTENDED)
        self.assertIn(rule, instruction_for(GRANT, windows, "zh"))
        for desk in (mac, windows):
            self.assertIn("one final wait()", instruction_for(GRANT, desk, "en"))
            route, = desk.routes(fragment("click(80,50); wait()"), view(10), GRANT)
            self.assertFalse(desk.is_wait(route))
            self.assertEqual(len(route.operations), 1)
        for code in ("click(80,50); wait(300)", "wait(); click(1,2)", "wait(300)",
                     "click(1,2); wait(); wait()", "release(); wait()", "wait();release()"):
            with self.subTest(code=code), self.assertRaises(ValueError):
                mac.routes(fragment(code), view(10), GRANT)
            self.assertFalse(mac.pending)
        route, = mac.routes(fragment("wait()"), view(10), GRANT)
        self.assertTrue(mac.is_wait(route))

    def test_only_current_call_names_are_accepted(self):
        for platform in ("windows", "macos", "linux"):
            desk = Desktop(SCOPE, profile=replace(PROFILE, platform=platform), options=EXTENDED)
            for code in ("typeText('hi')", "wait_for_observation()", "keyDown('w')", "keydown('w')",
                         "keyUp('w')", "keyup('w')", "pressKey('w')", "mouseMove(1,2)",
                         "mouseMoveRelative(1,2)", "releaseAll()", "exec_command('dir')"):
                with self.subTest(platform=platform, code=code), self.assertRaises(ValueError):
                    desk.routes(fragment(code), view(10), GRANT)
                self.assertFalse(desk.pending)
            for code in ("type('hi')", "wait()", "key('w')", "move(1,2)", "moveBy(1,2)", "release()"):
                with self.subTest(platform=platform, code=code):
                    self.assertTrue(desk.routes(fragment(code), view(10), GRANT))

    def test_profiles_config_and_server_use_one_language_table(self):
        self.assertEqual(set(DIALECTS), set(FRONTENDS))
        for name, spec in DIALECTS.items():
            config = {"client": {"action_protocol": name}}
            options, _ = client_options(config)
            self.assertEqual(options.timeline, spec.supports_timeline)
            profile = DesktopProfile.for_device("windows", "window", name, timeline=options.timeline)
            desk = self.connected(options, profile)
            self.assertIsInstance(desk.protocol, FRONTENDS[name])
            self.assertEqual(profile, wire.decode(wire.encode(
                desktop_offer(GRANT, SCREEN, options, profile=profile))).profile)
        for name, timing in (("legacy", True), ("other", False), ("short_js", None)):
            with self.assertRaises(ValueError):
                DesktopProfile("windows", "desktop", name, timing)
            with self.assertRaises(ValueError):
                client_options({"client": {"action_protocol": name}, "input": {"timeline": timing}})

    def test_disabled_preview_does_not_turn_an_unknown_stream_into_a_keypress(self):
        desk = Desktop(SCOPE, profile=PROFILE, options=EXTENDED, streams=StreamPolicy(()))
        with self.assertRaises(ValueError):
            list(commands(desk, replace(fragment("key('a')"), stream="timeline")))
        self.assertFalse(desk.pending)

    def test_disabled_preview_accepts_complete_input_once_even_from_a_stale_peer(self):
        for profile, name, event in (
            (WINDOWS, "type", fragment("type('hello')")),
            (WINDOWS, "say", fragment("say('hello')")),
            (PROFILE, "type", fragment("type('hello')")),
            (PROFILE, "say", fragment("say('hello')")),
        ):
            with self.subTest(lang=profile.dialect, kind=name):
                desk = Desktop(SCOPE, profile=profile, options=EXTENDED, streams=StreamPolicy(()))
                delta = replace(event, phase="delta", stream=name, text="hel", arguments_json=None)
                self.assertEqual(list(commands(desk, delta)), [])
                self.assertFalse(desk.pending)
                end = replace(event, offset=3, text="lo", stream=name)
                result, = commands(desk, end)
                if name == "type":
                    self.assertEqual((result.phase, result.offset), ("single", 0))
                    self.assertEqual(json.loads(result.arguments_json)["text"], "hello")
                else:
                    caption = json.loads(result.payload_json)
                    self.assertEqual((caption["phase"], caption["snapshot"]), ("commit", "hello"))
                self.assertFalse(list(commands(desk, end)))

    def test_stream_selection_requires_a_literal_tool_and_its_grant(self):
        live = build(GRANT, SETTINGS, ENDPOINT, foreground=MockEngine(SETTINGS.model.value),
                     background=None, decode=decode_rgb, cli=CLI(), protocol=Structured())
        self.assertEqual(live.harness.memory.options.stream_names, ("type", "say"))
        self.assertIn("click", [t["function"]["name"] for t in live.harness.tools])
        for inputs, overlay, expected in (
                (True, False, ("js",)), (False, True, ("js",)), (False, False, ())):
            grant = replace(GRANT, input=inputs, overlay=overlay)
            h = assemble(grant=grant).harness
            self.assertEqual(h.memory.options.stream_names, expected)

    def test_only_requested_previews_are_advertised(self):
        for whitelist, expected in (
                (("say", "wait_for_observation", "annotate"), ()),
                (("js", "unknown"), ("js",))):
            settings = replace(SETTINGS, sampling=replace(SETTINGS.sampling, stream_names=whitelist))
            h = assemble(settings, grant=replace(GRANT, input=False)).harness
            self.assertEqual(h.memory.options.stream_names, expected)
            self.assertEqual([t["function"]["name"] for t in h.tools], ["js"])

    def test_language_and_stream_policy_matrix(self):
        for model in Model:
            for dialect in ("short_js",):
                profile = replace(PROFILE, dialect=dialect, timeline=dialect == "short_js")
                device = replace(TIMED, timeline=profile.timeline)
                offer = desktop_offer(GRANT, SCREEN, device, profile=profile)
                endpoint = Endpoint.from_offer(offer, scale="1/2")
                for typing, say in ((True, True), (False, True), (True, False), (False, False)):
                    with self.subTest(model=model, lang=dialect, typing=typing, say=say):
                        actions = replace(SETTINGS.actions, stream_type=typing, type_paste=typing,
                                          stream_say=say)
                        settings = replace(SETTINGS, model=model, actions=actions)
                        restricted = replace(settings, sampling=replace(settings.sampling, stream_names=()))
                        with self.assertRaisesRegex(PermissionError, "requires streaming type"):
                            assemble(restricted, endpoint)
                        # Without keyboard/mouse authority the overlay still works, even
                        # when no stream is selected. Compare like-for-like tool grants.
                        viewer = replace(GRANT, input=False)
                        view_endpoint = Endpoint.from_offer(replace(offer, grant=viewer), scale="1/2")
                        limited = assemble(restricted, view_endpoint, grant=viewer).harness
                        regular = assemble(settings, view_endpoint, grant=viewer).harness
                        self.assertEqual(limited.memory.options.stream_names, ())
                        self.assertEqual(limited.memory.options.stream_kinds, ())
                        self.assertEqual(limited.tools, regular.tools)
                        self.assertNotIn("stream before closure", limited.memory.instruction)
                        self.assertNotIn("Typing may begin", limited.memory.instruction)
                        if not typing:
                            with self.assertRaisesRegex(PermissionError, "requires streaming type"):
                                assemble(settings, endpoint)
                            continue
                        h = assemble(settings, endpoint).harness
                        expected = ("js",)
                        self.assertEqual(h.memory.options.stream_names, expected)
                        self.assertEqual(set(h.memory.options.stream_kinds),
                                         {k for k, on in (("type", typing), ("say", say),
                                                          ("action", dialect == "short_js")) if on})
                        if dialect == "short_js":
                            self.assertEqual("stream before closure" in h.memory.instruction, typing)

    def connected(self, options, profile):
        offer = desktop_offer(GRANT, SCREEN, options, profile=profile)
        endpoint = Endpoint.from_offer(wire.decode(wire.encode(offer)), scale="1/2")
        return assemble(endpoint=endpoint).harness.actions

    def test_keyboard_only_holds_do_not_enable_mouse_holds(self):
        without_mouse = replace(TIMED, mouse_holds=False)
        desk = self.connected(without_mouse, PROFILE)
        prompt = instruction_for(GRANT, desk, "en")
        self.assertIn("down('w')", prompt)
        self.assertNotIn("mouseDown(", prompt)
        binding = Binding.make(view(10).source, SCREEN)
        key, = commands(desk, fragment("down('w')"))
        decode(key, binding, without_mouse)
        with self.assertRaises(ValueError):
            list(commands(desk, fragment("mouseDown('left')", "mouse")))
        full = Desktop(SCOPE, profile=PROFILE, options=EXTENDED)
        mouse, = commands(full, fragment("mouseDown('left')"))
        with self.assertRaises(ValueError):
            decode(mouse, binding, without_mouse)

    def test_transient_motion_without_permission_for_persistent_edges(self):
        options = replace(TIMED, key_holds=False, mouse_holds=False)
        desk = self.connected(options, PROFILE)
        binding = Binding.make(view(10).source, SCREEN)
        prompt = instruction_for(GRANT, desk, "en")
        self.assertIn("key('space',150", prompt)
        self.assertNotIn("down('w')", prompt)
        self.assertNotIn("mouseDown(", prompt)
        tap, = commands(desk, fragment("key('space',150);click(10,20)"))
        self.assertEqual(decode(tap, binding, options)[0].count, 2)
        with self.assertRaises(ValueError):
            list(commands(desk, fragment("down('w')", "bad")))
        full = Desktop(SCOPE, profile=PROFILE, options=EXTENDED)
        hold, = commands(full, fragment("down('w')"))
        with self.assertRaises(ValueError):
            decode(hold, binding, options)

    def test_non_timed_js_compiles_platform_shortcut(self):
        options, _ = client_options({"client": {"action_protocol": "short_js"},
                                     "input": {"timeline": False}})
        self.assertFalse(options.timeline)
        for platform, modifier in (("windows", "ctrl"), ("macos", "cmd")):
            profile = DesktopProfile(platform, "desktop", "short_js")
            desk = self.connected(replace(options, platform=platform), profile)
            prompt = instruction_for(GRANT, desk, "en")
            self.assertIn(f"key('{modifier}+s')", prompt)
            self.assertNotIn("key('space',150", prompt)
            a, = commands(desk, fragment(f"key('{modifier}+c')"))
            expected = "Control_L" if platform == "windows" else "Command_L"
            self.assertEqual((a.name, json.loads(a.arguments_json)),
                             ("key", {"chords": [[expected, "c"]]}))
            for unsupported in ("key('w',150)", "click(1,2,{hold:100})", "move(1,2,{at:0})"):
                with self.assertRaises(ValueError):
                    list(commands(desk, fragment(unsupported, "bad")))

    def test_timed_data_round_trip_preserves_strict_flags(self):
        desk = Desktop(SCOPE, options=EXTENDED, profile=PROFILE)
        event, = commands(desk, fragment("type('abc');key('Return')"))
        args = json.loads(event.arguments_json)
        self.assertEqual(ActionPlan.read(event.name, args).payload(), (event.name, args))
        args["steps"][1]["on_success"] = True
        with self.assertRaises(ValueError):
            ActionPlan.read(event.name, args)
