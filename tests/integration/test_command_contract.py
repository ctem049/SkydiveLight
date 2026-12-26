"""Contract checks that do not need a desktop or an inference service."""
from dataclasses import FrozenInstanceError, replace
import json
import unittest

from client.input.contract import Binding, InputOptions, decode
from server.actions.desktop import Desktop
from tests.standalone_tools import Structured
from shared.actions import ActionPlan, Operation
from shared.actions.capabilities import InputCapabilities
from shared.actions.commands import bind
from shared.actions.timed import Motion
from tests.server.fakes import GRANT, SCOPE, view
from tests.server.test_actions import command, dispatch
from tests.server.test_live import EXTENDED


class CommandContract(unittest.TestCase):
    def setUp(self):
        self.view = view(10)
        frame = self.view.source
        self.bound = Binding.make(frame, ((0, 0, frame.width, frame.height),))
        self.desk = Desktop(SCOPE, options=EXTENDED)

    def test_invalid_plugin_output_is_rejected_before_dispatch_and_at_device(self):
        class Injected(Structured):
            def decode(self, fragment, prefix, view):
                return [Operation("keydown", {"chords": [["Shift_L"]]}), bad]

        valid, = dispatch(self.desk, command("key('x')"))
        for bad in (Operation("key", {"chords": [["a"]], "repeat": True}),
                    Operation("type", {"text": "hello", "allow_paste": True}),
                    Operation("click", {"x": 0, "y": -1}),
                    Operation("scroll", {"direction": "left", "unexpected": 1}),
                    Operation("mousemove", {"x": False, "y": 0}),
                    Operation("drag", {"button": 1})):
            with self.subTest(operation=bad.name):
                packet = replace(valid, name=bad.name, arguments_json=json.dumps(bad.args))
                with self.assertRaises(ValueError):
                    decode(packet, self.bound, InputOptions(type_paste=False))
                desk = Desktop(SCOPE, options=EXTENDED, protocol=Injected())
                self.assertFalse(desk.plan(replace(command(""), name="click"), self.view, GRANT, 0))
                self.assertFalse(desk.pending or desk.held)

    def motion_plans(self, motion):
        plan = ActionPlan((Operation("timeline", {"motions": (motion,)}),))
        return plan, ActionPlan.read(*json.loads(json.dumps(plan.payload())))

    def bind_motion(self, plan):
        caps = InputCapabilities.resolve(EXTENDED, timeline=True)
        return bind(plan, caps, "windows", self.bound.point, phase="single", compound=False)

    def test_compiled_and_wire_motion_reject_the_same_invalid_arguments(self):
        for motion in (Motion("relative", delta=(True, 0)), Motion("relative", delta=(16385, 0)),
                       Motion("relative", delta=(1,)), Motion("tap", keys=tuple("abcdefgh"), duration=35)):
            for plan in self.motion_plans(motion):
                with self.subTest(motion=motion, form=type(plan.operations[0].args["motions"])):
                    with self.assertRaises(ValueError):
                        self.bind_motion(plan)

    def test_both_forms_bind_geometry_once_and_preserve_delta_boundaries(self):
        frame = self.view.source
        self.bound = Binding.make(frame, ((-20, -10, frame.width - 20, frame.height - 10),))
        for motion in (Motion("relative", delta=(-16384, 16384)), Motion("move", points=((4, 5),))):
            for plan in self.motion_plans(motion):
                step, = self.bind_motion(plan)
                actual, = step.motions
                self.assertEqual(actual.delta, motion.delta)
                self.assertEqual(actual.points, ((-16, -5),) if motion.points else ())

    def test_chords_are_immutable_and_wire_case_is_preserved(self):
        action, = dispatch(self.desk, command("key('ctrl+C')"))
        payload = json.loads(action.arguments_json)
        self.assertEqual(payload, {"chords": [["Control_L", "c"]]})
        self.assertEqual(ActionPlan.read(action.name, payload).payload(), ("key", payload))
        step, = decode(action, self.bound, InputOptions())
        self.assertEqual(step.chords, (("Control_L", "c"),))
        with self.assertRaises(FrozenInstanceError):
            step.chords = ()
        with self.assertRaises(TypeError):
            step.chords[0][0] = "F8"
