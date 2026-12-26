"""Model content, explicit visual replies and drawing lifetime are distinct."""

from dataclasses import replace
import json
import unittest

from server.actions.channels import Capacity, Channels
from server.actions.desktop import Desktop
from shared.events import AnnotationState, Control
from tests.server.fakes import SCOPE, view
from tests.server.test_actions import command, dispatch, payload
from tests.server.test_live import EXTENDED, Run, until


class Visual(unittest.IsolatedAsyncioTestCase):
    async def test_preview_replacement_final_and_public_content(self):
        run = Run(self)
        turn = await run.start()
        turn.content(0, "Answer\n[TASK=DONE]")
        public = payload(await run.command())
        self.assertEqual(public, {"source": "content", "text": "Answer"})
        turn.emit(0, "s", "say", "delta", 0, "One", None, "say")
        turn.emit(0, "s", "say", "delta", 2, "e!", None, "say")
        turn.emit(0, "s", "say", "commit", 4, "", '{"text":"One!"}', "say")
        turn.emit(0, "t", "say", args='{"text":"Two"}')
        first, second, final, other = [payload(await run.command()) for _ in range(4)]
        self.assertEqual(first["source"], "say")
        self.assertEqual(first["uid"], second["uid"])
        self.assertEqual(second["uid"], final["uid"])
        self.assertGreater(other["uid"], final["uid"])
        self.assertEqual((first["phase"], first["snapshot"]), ("preview", "One"))
        self.assertEqual((second["phase"], second["snapshot"]), ("preview", "One!"))
        self.assertEqual((final["phase"], final["snapshot"]), ("commit", "One!"))
        self.assertEqual(final["text"], "")

    async def test_preview_cancel_on_turn_end_and_explicit_cancel(self):
        for explicit in (True, False):
            run = Run(self)
            turn = await run.start()
            turn.emit(0, "s", "say", "delta", 0, "Hello", None, "say")
            first = payload(await run.command())
            if explicit:
                await run.h.control(Control(SCOPE, 1, "cancel"))
            else:
                turn.end()
                await until(lambda: bool(run.h.results))
            final = payload(await run.command())
            self.assertEqual((final["phase"], final["uid"], final["snapshot"]),
                             ("cancel", first["uid"], ""))
            self.assertTrue(run.h.commands.empty())
            await run.close()

    async def test_pressure_does_not_merge_content_or_another_uid(self):
        desk = Desktop(SCOPE)
        queue = Channels(Capacity(displays=2), desk)
        for i in range(3):
            event = replace(command(f"say('{i}')"), call_id=str(i))
            overlay, = dispatch(desk, event)
            queue.put_nowait((0, overlay))
        self.assertEqual(queue.qsize(), 2)
        current = replace(overlay, payload_json=json.dumps({"source": "content", "text": "x"}))
        queue.put_nowait((0, current))
        self.assertEqual(payload((await queue.get())[1])["snapshot"], "2")
        self.assertEqual(payload((await queue.get())[1]), {"source": "content", "text": "x"})

    async def test_one_slot_keeps_latest_snapshot(self):
        desk = Desktop(SCOPE)
        queue = Channels(Capacity(displays=1), desk)
        first = replace(command(""), phase="delta", text="a", stream="say",
                        arguments_json=None)
        for item in (first, replace(first, text="b", offset=1),
                     replace(command("say('abc')"), stream="say", text="c", offset=2)):
            overlay, = dispatch(desk, item)
            queue.put_nowait((0, overlay), call_id=item.call_id)
        self.assertEqual(queue.qsize(), 1)
        data = payload((await queue.get())[1])
        self.assertEqual((data["phase"], data["snapshot"]), ("commit", "abc"))


class Ink(unittest.TestCase):
    def draw(self, shape, points, *, desk=None, **kw):
        args = dict(shape=shape, points=points, **kw)
        return dispatch(desk or Desktop(SCOPE), command(f"annotate({json.dumps(args)})"))

    def test_empty_strokes_and_bounding_boxes(self):
        for shape in ("arrow", "line", "box", "circle"):
            self.assertFalse(self.draw(shape, [[1, 2], [1, 2]]))
            self.assertEqual(bool(self.draw(shape, [[1, 2], [1, 3]])), shape in ("arrow", "line"))
            self.assertEqual(bool(self.draw(shape, [[1, 2], [2, 2]])), shape in ("arrow", "line"))
        self.assertFalse(self.draw("line", [[1, 1]] * 64))
        self.assertTrue(self.draw("line", [[1, 1], [2, 2], [1, 1]]))

    def test_removal_waits_for_adoption_and_ignores_old_grants(self):
        desk = Desktop(SCOPE, options=replace(EXTENDED, show_progress=False))
        desk.annotations(AnnotationState(replace(SCOPE, epoch=98), 3, False))
        self.assertNotIn("Annotations", desk.feedback(view(9)))
        desk.annotations(AnnotationState(SCOPE, 1, False))
        self.assertIn("visible", desk.feedback(view(10)))
        previous = desk.version
        desk.annotations(AnnotationState(SCOPE, 0, True))
        self.assertIn("disappeared", desk.feedback(view(11)))
        desk.acknowledge(previous)
        self.assertIn("disappeared", desk.feedback(view(12)))
        desk.acknowledge(desk.version)
        self.assertNotIn("disappeared", desk.feedback(view(13)))

    def test_duration_persistence_and_clear(self):
        points = [[1, 2], [3, 4]]
        self.assertFalse(self.draw("arrow", points, persistent=True))
        self.assertFalse(self.draw("arrow", points, persistent=False))
        self.assertFalse(self.draw("clear", [], persistent=True))
        mark, = self.draw("arrow", points)
        self.assertEqual(payload(mark)["duration_ms"], 7000)
        self.assertNotIn("limit", payload(mark))
        mark, = self.draw("arrow", points, desk=Desktop(SCOPE, options=EXTENDED), persistent=True)
        self.assertTrue(payload(mark)["persistent"])
        self.assertEqual(payload(mark)["limit"], 16)
        self.assertEqual(payload(mark)["duration_ms"], 30000)
        clear, = self.draw("clear", [], text="unused", color="blue")
        self.assertEqual(clear.kind, "clear")
        self.assertNotIn("text", payload(clear))
