"""Authorization, tool selection and dispatch are distinct, payload-free facts."""
from dataclasses import replace
import unittest

from server.actions.desktop import Desktop
from server.actions.short_js import ShortJS
from server.observation import Region
from shared.events import Control
from tests.server.fakes import GRANT, SCOPE, view
from tests.server.test_actions import TIMED_PROFILE, dispatch, command, payload
from tests.server.test_live import Run, until


class Decisions(unittest.IsolatedAsyncioTestCase):
    async def test_application_start_and_rejections_are_distinguishable(self):
        for model in ("qwen4", "deepseek"):
            with self.subTest(model=model):
                run = Run(self, model, protocol=ShortJS())
                self.assertIn("ctrl+Escape", run.memory.instruction)
                turn = await run.start()
                turn.emit(0, "idle", "js", args=command("wait()").arguments_json)
                for i, cmd in enumerate(("key('Super_L+r')", "key('F10')", "unknown-private",
                                         "key('ctrl+Escape')")):
                    turn.emit(0, str(i), "js", args=command(cmd).arguments_json)
                action = await run.command()
                self.assertEqual(payload(action)["chords"], [["Control_L", "Escape"]])
                self.assertTrue(run.h.commands.empty())
                turn.end()
                await until(lambda: bool(run.h.results))
                self.assertIn("Ctrl+Escape", run.h.tool_results[1]["content"])
                self.assertEqual(run.h.tool_results[-1]["content"], "")

    async def test_no_permission_never_advertises_or_dispatches_input(self):
        run = Run(self, grant=replace(GRANT, input=False), protocol=ShortJS())
        self.assertNotIn("ctrl+Escape", run.memory.instruction)
        turn = await run.start()
        turn.emit(0, "id", "js", args=command("key('ctrl+Escape')").arguments_json)
        turn.end()
        await until(lambda: bool(run.h.results))
        self.assertTrue(run.h.commands.empty())
        self.assertIn("permission not granted", run.h.tool_results[0]["content"])

    async def test_ownership_blocks_without_replay(self):
        run = Run(self, protocol=ShortJS())
        await run.h.control(Control(SCOPE, 0, "manual", changed_ns=9))
        turn = await run.start()
        args = command("key('ctrl+Escape')").arguments_json
        turn.emit(0, "private", "js", args=args)
        turn.end()
        await until(lambda: bool(run.h.results))
        self.assertIn("user has control", run.h.tool_results[0]["content"])
        await run.h.control(Control(SCOPE, 0, "handoff", changed_ns=11))
        self.assertTrue(run.h.commands.empty())
        fresh = await run.start(12)
        fresh.emit(0, "fresh", "js", args=args)
        self.assertEqual((await run.command()).basis.frame.seq, 12)
        fresh.end()
        await until(lambda: len(run.h.results) == 2)

    def test_padding_rejected_without_clamping_or_coordinate_echo(self):
        desk = Desktop(SCOPE)
        sample = replace(view(10), content=Region(5, 5, 246, 246))
        fragment = command("click(42,254)")
        with self.assertRaisesRegex(ValueError, "point outside active image") as error:
            desk.routes(fragment, sample, GRANT)
        reason = str(error.exception)
        self.assertNotIn("254", desk.rejection(fragment, reason))
        self.assertFalse(desk.pending)
