"""Opt-in real AppKit, ScreenCaptureKit and Quartz session against a private RTC peer."""
import asyncio
import json
import os
from secrets import randbits
import subprocess
import sys
from time import monotonic, perf_counter_ns
import unittest
from unittest.mock import patch

from client.app import desktop_worker
from client.app.macos.choices import Choices
from deployment.macos.connection import ConnectionManager
from shared.events import Action, AnnotationState, Basis, MediaStatus, Overlay, Receipt
from tests.macos.test_session import CATALOG, LIBRARY, config
from tests.rtc.credentials import contexts
from transport import RtcConfig, listen
from transport.signaling import TASK_ALPN


@unittest.skipUnless(sys.platform == "darwin" and os.getenv("SKYDIVELIGHT_TEST_MAC_WINDOW") == "1" and LIBRARY,
                     "requires explicit window opt-in and a local RTC library")
class PanelSession(unittest.TestCase):
    def test_grant_board_annotation_and_emergency_stop(self):
        import AppKit as A
        from client.app.macos.panel import Panel
        app = A.NSApplication.sharedApplication()
        app.setActivationPolicy_(A.NSApplicationActivationPolicyRegular)
        app.finishLaunching()
        _, tls, identity, directory = contexts(self)
        tls.set_alpn_protocols([TASK_ALPN])
        rtc = dict(library=LIBRARY, bind_address="127.0.0.1", timeout=6, media_reports=True)
        loop = self.enterContext(desktop_worker())
        self.enterContext(patch("client.app.macos.panel.Choices", return_value=Choices(directory/"choices.json")))
        marker = randbits(61) | 1
        self.enterContext(patch("client.platform.macos.session.randbits", return_value=marker))

        def wait_for(check, message, timeout=10):
            deadline = monotonic() + timeout
            while not check():
                if monotonic() > deadline:
                    self.fail(message)
                event = app.nextEventMatchingMask_untilDate_inMode_dequeue_(
                    A.NSEventMaskAny, A.NSDate.dateWithTimeIntervalSinceNow_(.02),
                    A.NSDefaultRunLoopMode, True)
                if event is not None:
                    app.sendEvent_(event)
                app.updateWindows()

        def run(coro):
            job = asyncio.run_coroutine_threadsafe(coro, loop)
            wait_for(job.done, "test peer timed out")
            return job.result()

        async def inspect(cert):
            self.assertEqual(cert, identity)
            return CATALOG

        def authorize(cert, offer):
            return (cert == identity and offer.device_profile.target == "window"
                    and offer.device_profile.platform == "macos" and not offer.grant.audio)

        listener = run(listen(host="127.0.0.1", port=0, tls=tls, config=RtcConfig(**rtc),
                              inspect=inspect, authorize=authorize))
        self.addCleanup(lambda: run(listener.close()))
        child = subprocess.Popen([sys.executable, "-B", "-m", "tests.macos.board", str(marker)],
                                 stdout=subprocess.PIPE, text=True)
        self.addCleanup(child.wait, 5)
        self.addCleanup(child.terminate)
        ident = int(child.stdout.readline())
        cfg = config(expected_model="QWEN", target="window", manual_priority=True, show_cursor=False)
        cfg["network"].update(port=listener.port, ca=str(directory/"ca.pem"),
                              certificate=str(directory/"client"), key=str(directory/"client"))
        cfg.update(rtc=rtc, encoder=dict(video_codec="libx264", fps=12))
        owner = Panel.alloc().init()
        owner.setup(loop, cfg, ConnectionManager, None)
        self.addCleanup(A.NSStatusBar.systemStatusBar().removeStatusItem_, owner.tray)
        self.addCleanup(owner.window.orderOut_, None)
        self.addCleanup(owner.timer.invalidate)

        def find_board():
            owner.refresh_(None)
            return any(s.pid == child.pid and s.identifier == ident
                       for t in owner.targets for s in t.surfaces)

        wait_for(find_board, "test window not visible")
        self.assertTrue(all(t.kind == "window" for t in owner.targets))
        owner.inspect_(None)
        wait_for(lambda: not owner.probe, "connection check timed out")
        self.assertEqual(owner.catalog, CATALOG, owner.info.stringValue())
        wait_for(app.isActive, "panel did not become active")
        # Exercise the native preference controls without a blocking modal prompt.
        with patch.object(A, "NSAlert") as alert:
            dialog = alert.alloc.return_value.init.return_value
            dialog.runModal.return_value = A.NSAlertFirstButtonReturn
            owner.settings_(None)
            form, = dialog.setAccessoryView_.call_args.args
            menus = [item for item in form.subviews() if isinstance(item, A.NSComboBox)]
            self.assertEqual(len(menus), 2)
            self.assertIn("2.5", menus[0].objectValues())
            self.assertIn("145", menus[1].objectValues())
            self.assertEqual(owner.preferences, CATALOG.defaults)
        index, = (i for i, t in enumerate(owner.targets) if t.surfaces[0].pid == child.pid
                  and t.surfaces[0].identifier == ident)
        owner.target.selectItemAtIndex_(index)
        owner.targetChanged_(owner.target)
        self.assertFalse(owner.mic.isEnabled())
        for item in (owner.input, owner.overlay):
            self.assertTrue(item.isEnabled())
            item.setState_(1)
        with patch.object(A, "NSAlert") as dialog:
            owner.begin_(None)
            dialog.alloc.assert_not_called()
        view = owner.view
        self.assertIsNotNone(view, owner.status.stringValue())
        try:
            self.assertTrue(view.grant.overlay and view.grant.input)
            accepted = asyncio.run_coroutine_threadsafe(listener.accept(), loop)
            wait_for(lambda: accepted.done() or view.snapshot().done, "grant timed out")
            self.assertFalse(view.snapshot().done, (owner.status.stringValue(), view.snapshot().error))
            offer, peer = accepted.result()
            self.addCleanup(lambda: run(peer.close()))
            self.assertEqual(offer.grant, view.grant)
            self.assertEqual(offer.transport, "source")
            wait_for(lambda: not owner.window.isVisible() and not view.snapshot().manual,
                     "panel did not finish native handoff")
            self.assertTrue(view.control.mask & 20)
            wait_for(lambda: A.NSWorkspace.sharedWorkspace().frontmostApplication().processIdentifier() == child.pid,
                     "the selected board did not become frontmost", 3)
            # The manual handoff barrier deliberately invalidates frames from startup.
            async def fresh_frame():
                after = perf_counter_ns()
                async for packet in peer.video():
                    if packet.frame.captured_ns > after:
                        return packet.frame
                raise AssertionError("local video ended before handoff")

            frame = run(fresh_frame())
            basis = Basis("board", 0, frame)
            scope = offer.grant.scope
            run(peer.dispatch(MediaStatus(scope, "video", "ready", 1, frame_seq=frame.seq)))
            events = peer.events()

            async def receive(cls):
                async with asyncio.timeout(5):
                    async for event in events:
                        if isinstance(event, cls):
                            return event
                raise AssertionError("unexpected end of local control connection")

            mark = dict(source="annotate", uid=1, shape="arrow", points=[[200, 180], [400, 240]])
            run(peer.dispatch(Overlay(scope, "test", "ink", json.dumps(mark), basis)))
            self.assertEqual(run(receive(AnnotationState)).visible, 1)
            run(peer.dispatch(Overlay(scope, "erase", "clear", "{}", basis)))
            self.assertTrue(run(receive(AnnotationState)).disappeared)
            generation = view.snapshot().generation
            run(peer.dispatch(Action("op/1", generation, basis, "type", '{"text":"Mac好"}', "begin")))
            run(peer.dispatch(Action("op/1", generation, basis, "type", "{}", "commit", 4)))
            receipt = run(receive(Receipt))
            self.assertEqual(receipt.status, "completed", receipt.reason)
            owner.pause_(None)
            wait_for(lambda: view.snapshot().paused, "pause was not acknowledged")
            owner.pause_(None)
            wait_for(lambda: not view.snapshot().paused, "resume was not acknowledged")
            owner.stop_(None)
            wait_for(lambda: owner.view is None, "emergency stop did not drain")
            self.assertIsNone(owner.controller.active)
            self.assertIsNone(owner.layer)
            self.assertFalse(view.mapping.scope())
            self.assertFalse(view.snapshot().error)
            self.assertFalse(owner.input.state() or owner.mic.state())
            self.assertFalse((directory/"choices.json").exists())
            child.terminate()
            output = child.communicate(timeout=5)[0]
            self.assertEqual("".join(row[5:] for row in output.splitlines() if row.startswith("text ")), "Mac好")
        finally:
            view.stop()
            wait_for(lambda: view.snapshot().done, "worker still running")
