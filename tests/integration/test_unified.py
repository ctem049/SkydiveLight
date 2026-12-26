"""In-memory conformance checks. No UI, operating-system input or model service."""
from dataclasses import replace
import json
import unittest

from client.input.contract import Binding, InputOptions, decode
from tests.windows_input.fakes import BASIC_INPUT
from client.session.offer import desktop_offer
from server.actions.channels import Capacity, Channels
from server.actions.desktop import Desktop
from server.harness.guidance import instruction_for
from shared import wire
from shared.events import Control, Receipt
from shared.protocol.desktop import DesktopProfile
from tests.server.test_actions import command, dispatch, EXTENDED, GRANT, SCOPE, view


class Common(unittest.IsolatedAsyncioTestCase):
    async def test_dropped_tail_is_not_an_unsent_prefix(self):
        for sent in (False, True):
            desk = Desktop(SCOPE, options=EXTENDED)
            q = Channels(Capacity(), desk)
            delta = replace(command(""), phase="delta", arguments_json=None,
                            text="a", stream="type", delay_ms=8)
            for i in range(2):
                item, = dispatch(desk, replace(delta, offset=i))
                q.put_nowait((0, item))
                if sent and not i:
                    await q.get()
            q.discard("pause")
            desk.invalidate(Control(SCOPE, 1, "pause"))
            self.assertEqual(bool(desk.pending), sent)
            desk.record(Receipt(SCOPE, item.action_id, 0, "partial", 12))
            self.assertEqual([r[2] for r in desk.outcomes], ["partial" if sent else "not_sent"])

    def test_profile_is_explicit_and_keys_are_platform_bound(self):
        profile = DesktopProfile("macos", "display")
        offer = desktop_offer(GRANT, ((0, 0, 256, 256),), replace(BASIC_INPUT, platform="macos"), profile=profile)
        self.assertEqual(wire.decode(wire.encode(offer)), offer)
        desk = Desktop(SCOPE, profile=profile)
        prompt = instruction_for(GRANT, desk, "en")
        self.assertIn("macOS", prompt)
        self.assertNotIn("Alt+Tab", prompt)
        self.assertNotIn("ctrl+l", json.dumps(desk.declarations(GRANT)))
        cmd = command("key('cmd+c')")
        event, = dispatch(desk, cmd)
        f = event.basis.frame
        bound = Binding.make(f, ((0, 0, f.width, f.height),))
        self.assertEqual(decode(event, bound, replace(BASIC_INPUT, platform="macos"))[0].chords,
                         (("Command_L", "c"),))
        with self.assertRaises(ValueError):
            decode(event, bound, InputOptions())
        self.assertFalse(dispatch(Desktop(SCOPE), cmd))
