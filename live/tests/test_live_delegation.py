"""GPT-Live delegation timers and client interruption. No model, network or wall-clock waits."""
import asyncio
import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import websockets
from sophon_live import gateway


async def settle():
    # Let zero-delay timers, the tasks they start and their done callbacks run.
    for _ in range(6):
        await asyncio.sleep(0)


class LiveDelegation(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        p = mock.patch.multiple(gateway, DELEG_MODE="model", DELEG_QUIET_S=0, IDLE_UPDATE_S=60)
        p.start()
        self.addCleanup(p.stop)
        self.s = gateway.LiveSession(mock.AsyncMock(), None, None, None)
        self.s.started = True
        self.s.engine = mock.AsyncMock()
        self.addAsyncCleanup(self.s.close, "test over")

    async def delegate(self, cid="first"):
        await self.s._delegate({"call_id": cid, "arguments": {"task": cid}})
        return next(reversed(self.s.deleg))

    async def append(self, did, text, **kw):
        await self.s.on_event({"type": "session.commentary.append", "delegation_id": did, "content": text, **kw})

    async def test_disconnect_cancels_both_quiet_and_idle_timers(self):
        did = await self.delegate()
        await self.append(did, "12 degrees")
        d = self.s.deleg[did]
        quiet, idle = d["timer"], d["idle_timer"]
        await self.s.close("client_disconnected")
        await settle()
        self.s.engine.tool_result.assert_not_awaited()
        self.assertTrue(quiet.cancelled() and idle.cancelled())

    async def test_close_cancels_rules_timers(self):
        with mock.patch.multiple(gateway, DELEG_MODE="rules", RESULT_MIN_CHARS=15, PROGRESS_AFTER_S=60,
                                 SHORT_WAIT_S=60, RESULT_MERGE_S=60):
            a, b = await self.delegate(), await self.delegate("second")
            await self.append(a, "yes")
            await self.s.on_event({"type": "session.thinking.append", "delegation_id": b, "content": "checking"})
            await settle()
            await self.append(b, "12 degrees")
            await settle()
            d = self.s.deleg[b]
            timers = [self.s.deleg[a]["short_timer"], d["progress_timer"], d["merge_timer"]]
            await self.s.close("client_disconnected")
            self.assertTrue(all(t.cancelled() for t in timers))
            self.s.engine.tool_result.assert_not_awaited()

    async def test_close_after_the_timer_queued_its_flush(self):
        did = await self.delegate()
        loop = asyncio.get_running_loop()
        with mock.patch.object(loop, "call_later", lambda delay, fn, *args: loop.call_soon(fn, *args)):
            await self.append(did, "12 degrees")
        await asyncio.sleep(0)  # timer fired, flush task has not run yet
        await self.s.close("client_disconnected")
        await settle()
        self.s.engine.tool_result.assert_not_awaited()

    async def test_interrupt_stops_updates_before_waiting_for_cancel_and_keeps_next_turn(self):
        self.s.turn_mode = "client"  # half duplex: a cancel ends the turn and its delegations
        self.s.engine.cancel.side_effect = settle
        did = await self.delegate()
        await self.append(did, "12 degrees")
        await self.s.on_event({"type": "session.response.cancel"})
        await self.append(did, "late result")
        self.assertIsNone(self.s.deleg[did]["timer"])
        await self.s.on_event({"type": "session.input_audio.commit"})
        new = await self.delegate("second")
        await self.append(new, "23 degrees")
        await settle()
        calls = self.s.engine.tool_result.await_args_list
        self.assertEqual([(c.args[0], c.kwargs["speak"]) for c in calls], [("first", False), ("second", True)])
        self.assertIn("23 degrees", calls[-1].args[1])

    async def queue_call(self):
        self.s.engine.q = asyncio.Queue()
        self.s.tasks = [asyncio.create_task(self.s._engine_events())]
        await self.s.engine.q.put({"t": "tool_call", "name": "delegate", "call_id": "first", "arguments": {"task": "lookup"}})

    async def test_tool_call_received_while_cancel_is_in_flight_is_closed_silently(self):
        self.s.turn_mode = "client"  # half duplex: a cancel ends the turn and its delegations
        self.s.engine.cancel.side_effect = settle
        await self.queue_call()
        await self.s.on_event({"type": "session.response.cancel"})
        self.assertFalse(self.s.deleg)
        self.s.engine.tool_result.assert_awaited_once_with("first", mock.ANY, speak=False)

    async def test_interrupt_while_the_tool_call_waits_for_the_transcript(self):
        self.s.turn_mode = "client"  # half duplex: a cancel ends the turn and its delegations
        self.s.asr_task = asyncio.get_running_loop().create_future()
        await self.queue_call()
        await settle()
        await self.s.on_event({"type": "session.response.cancel"})
        await self.s.on_event({"type": "session.input_audio.commit"})
        self.s.asr_task.set_result(None)
        await settle()
        self.assertFalse(self.s.deleg)
        self.s.engine.tool_result.assert_awaited_once_with("first", mock.ANY, speak=False)

    async def test_close_while_the_tool_call_waits_for_the_transcript(self):
        self.s.asr_task = asyncio.get_running_loop().create_future()
        await self.queue_call()
        await settle()
        await self.s.close("client_disconnected")
        self.s.asr_task.set_result(None)
        await settle()
        self.assertFalse(self.s.deleg)
        self.s.engine.tool_result.assert_not_awaited()

    async def test_silent_result_only_stops_its_own_delegation(self):
        a, b = await self.delegate(), await self.delegate("second")
        await self.append(a, "cancel this")
        await self.append(b, "12 degrees")
        await self.append(a, "ignore", speak=False)
        await settle()
        calls = self.s.engine.tool_result.await_args_list
        self.assertEqual([(c.args[0], c.kwargs["speak"]) for c in calls], [("first", False), ("second", True)])

    async def test_active_idle_update_is_still_followed_by_the_result(self):
        with mock.patch.object(gateway, "IDLE_UPDATE_S", 0):
            did = await self.delegate()
            await settle()
            await self.append(did, "12 degrees")
            await settle()
        calls = self.s.engine.tool_result.await_args_list
        self.assertEqual([c.kwargs["final"] for c in calls], [False, True])
        self.assertIn("12 degrees", calls[-1].args[1])

    async def test_failed_send_does_not_skip_cleanup(self):
        did = await self.delegate()
        idle = self.s.deleg[did]["idle_timer"]
        self.s.ws.send.side_effect = websockets.ConnectionClosed(None, None)
        await self.s.send({"type": "session.output_audio.delta"})
        await self.s.close("client_disconnected")
        await self.s.close("client_disconnected")
        self.s.engine.close.assert_awaited_once()
        self.assertTrue(idle.cancelled())

    async def test_engine_error_can_finish_close_from_the_event_task(self):
        self.s.engine.q = asyncio.Queue()
        self.s.ws.close.side_effect = settle
        self.s.tasks = [asyncio.create_task(self.s._engine_events())]
        await self.s.engine.q.put({"t": "error", "message": "engine connection closed"})
        await asyncio.wait_for(self.s.tasks[0], 1)
        self.s.engine.close.assert_awaited_once()
