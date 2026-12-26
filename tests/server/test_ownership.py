"""Client-clock manual ownership, independent of the inference generation."""

from dataclasses import replace
import unittest

from server.actions.desktop import Desktop
from shared.events import Control, Overlay
from tests.server.fakes import GRANT, SCOPE, observe, view, words
from tests.server.test_live import EXTENDED
from tests.server.test_actions import TIMED_PROFILE, dispatch, command
from tests.server.test_live import Run, until


def change(kind, stamp, generation=0):
    return Control(SCOPE, generation, kind, changed_ns=stamp)


class Ownership(unittest.IsolatedAsyncioTestCase):
    async def test_handoff_blocks_old_text_and_delayed_frames_until_new_capture(self):
        run = Run(self)
        turn = await run.start()
        turn.emit(0)
        click = await run.command()
        run.source.send(observe(11))
        await turn.added.get()
        turn.settle()
        self.assertTrue(run.h.deliverable(0, click))
        await run.h.control(change("manual", 12))
        self.assertFalse(run.h.deliverable(0, click))
        run.source.send(observe(None, words(1, "still here")))
        text, _, _ = await turn.added.get()
        self.assertIn("user has control", text)
        turn.settle()
        turn.emit(2, "manual")
        turn.content(2, "observing")
        self.assertIsInstance(await run.command(), Overlay)
        await run.h.control(change("handoff", 14))
        self.assertFalse(run.h.deliverable(0, click))
        for rev, item in ((3, observe(None, words(1, "next", uid="v"))),
                          (4, observe(13)), (5, observe(14))):
            run.source.send(item)
            text, _, _ = await turn.added.get()
            self.assertIn("frame predates handoff", text)
            turn.settle()
            turn.emit(rev, str(rev))
        run.source.send(observe(15))
        text, _, _ = await turn.added.get()
        self.assertIn("Use this fresh frame", text)
        self.assertTrue(run.actions.resume_pending)
        turn.settle()
        await until(lambda: not run.actions.resume_pending)
        turn.emit(6, "fresh")
        self.assertEqual((await run.command()).basis.frame.seq, 15)
        self.assertTrue(run.h.commands.empty())
        self.assertEqual(run.h.generation, 0)

    async def test_explicit_resume_without_stamp_requires_another_frame(self):
        run = Run(self)
        turn = await run.start()
        await run.h.control(Control(SCOPE, 1, "pause"))
        await run.h.control(Control(SCOPE, 2, "resume"))
        run.source.send(observe(None, words(1, "no new pixels")))
        text, _, _ = await turn.added.get()
        self.assertIn("frame predates handoff", text)
        turn.settle()
        turn.emit(1, "old")
        run.source.send(observe(11))
        await turn.added.get()
        turn.settle()
        turn.emit(2, "new")
        self.assertEqual((await run.command()).basis.frame.seq, 11)
        self.assertTrue(run.h.commands.empty())

    def test_foreign_stale_and_nonmonotonic_events_do_not_release_manual_hold(self):
        desk = Desktop(SCOPE, options=EXTENDED, profile=TIMED_PROFILE)
        dispatch(desk, command("down('ctrl');mouseDown('left')"))
        self.assertTrue(desk.held)
        self.assertTrue(desk.ownership(change("manual", 20)))
        self.assertFalse(desk.held)
        for event in (change("handoff", 19), change("handoff", 20),
                      change("handoff", 21, 1), change("handoff", None),
                      replace(change("handoff", 21), scope=replace(SCOPE, epoch=8))):
            self.assertFalse(desk.ownership(event))
        self.assertTrue(desk.manual)
        self.assertTrue(desk.ownership(change("handoff", 21)))
        self.assertIsNone(desk.input_block(view(22).source))
        self.assertIn("predates", desk.input_block(view(21).source))
        self.assertIn("fresh", desk.feedback(view(22)))
        self.assertIn("fresh", desk.feedback(view(23)))
        desk.acknowledge(desk.version)
        self.assertNotIn("fresh", desk.feedback(view(24)))

    def test_shared_operation_never_bypasses_explicit_pause_or_revoke(self):
        desk = Desktop(SCOPE, manual_priority=False)
        self.assertFalse(desk.ownership(change("manual", 12)))
        self.assertIsNone(desk.input_block(view(10).source))
        desk.invalidate(Control(SCOPE, 1, "pause"))
        self.assertTrue(desk.input_block(view(13).source))
        desk.invalidate(change("resume", 14, 2))
        self.assertTrue(desk.input_block(view(14).source))
        self.assertIsNone(desk.input_block(view(15).source))
        desk.invalidate(Control(SCOPE, 2, "revoke"))
        self.assertTrue(desk.input_block(view(16).source))
