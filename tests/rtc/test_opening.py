"""Readiness, local cancellation, and phase-specific handshake failures."""
import asyncio
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, Mock, patch

from client.app._session import Status
from client.app._status import _end_message
from shared.protocol.failures import SetupTimeout, error_tag
from transport.records import frame
from transport.signaling import Connection, _open_media
from tests.rtc.test_rtc import OFFER


class Opening(IsolatedAsyncioTestCase):
    async def test_eof_interrupts_pending_ice(self):
        reader = asyncio.StreamReader()
        reader.feed_eof()
        closed = asyncio.Event()

        async def blocked():
            try:
                await asyncio.Event().wait()
            finally:
                closed.set()

        with self.assertRaises(asyncio.IncompleteReadError):
            await asyncio.wait_for(_open_media(Mock(wait_open=blocked), reader, self.fail), 1)
        self.assertTrue(closed.is_set())

    async def test_remote_ready_cannot_skip_local_ready_or_consume_control(self):
        reader = asyncio.StreamReader()
        reader.feed_data(frame(b"ready") + b"next")
        release = asyncio.Event()
        phases = []
        job = asyncio.create_task(_open_media(Mock(wait_open=release.wait), reader, phases.append))
        await asyncio.sleep(0)
        self.assertFalse(job.done())
        release.set()
        await asyncio.wait_for(job, 1)
        self.assertEqual(phases, ["confirm"])
        self.assertEqual(await reader.readexactly(4), b"next")

    async def test_timeout_phase_and_cleanup_no_replay(self):
        for stage in ("control", "gather", "answer", "media", "confirm"):
            with self.subTest(stage=stage):
                reader = asyncio.StreamReader()
                writer = Mock()
                writer.get_extra_info.return_value.selected_alpn_protocol.return_value = None
                conn = object.__new__(Connection)
                conn.config = Mock(timeout=0.12)
                conn.inspected_peer = None
                conn._take = AsyncMock(return_value=(reader, writer, None, None))
                peer = Mock(local_description=AsyncMock(return_value=b"local"),
                            wait_open=AsyncMock(), close=AsyncMock())
                if stage == "control":
                    conn._take.side_effect = TimeoutError
                if stage == "gather":
                    peer.local_description.side_effect = TimeoutError
                if stage in ("media", "confirm"):
                    reader.feed_data(frame(b"answer") + frame(b"remote"))
                if stage == "media":
                    peer.wait_open.side_effect = asyncio.Event().wait
                with (patch("transport.signaling.Client", return_value=peer),
                      patch("transport.signaling._send", new_callable=AsyncMock) as send,
                      patch("transport.signaling._finish", new_callable=AsyncMock) as finish,
                      patch("transport.signaling._profile", new_callable=AsyncMock, return_value=OFFER),
                      patch("transport.signaling._sdp", return_value=b"remote")):
                    with self.assertRaises(SetupTimeout) as caught:
                        await conn.connect(OFFER)
                self.assertEqual(conn._take.await_count, 1)
                self.assertEqual(send.await_count, int(stage not in ("control", "gather")))
                self.assertEqual(finish.await_count, int(stage != "control"))
                self.assertEqual(peer.close.await_count, int(stage != "control"))
                tag = error_tag(caught.exception)
                self.assertEqual(tag, "setup.timeout." + stage)
                for i, word in enumerate(("超时", "timed out")):
                    message = _end_message(Status(error=tag), lambda *labels: labels[i])
                    self.assertIn(word, message.lower())
