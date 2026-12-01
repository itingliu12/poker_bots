"""Exercise the actual async client loop with a fake in-memory transport."""
import asyncio
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from j_poker_bot import bot_client
from feature.ai_strategy.strategy import Decision


class FakeSocket:
    def __init__(self, messages):
        self.messages = iter(messages)
        self.sent = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        pass

    async def send(self, message):
        self.sent.append(json.loads(message))

    async def recv(self):
        try:
            return json.dumps({"type": "state", "payload": next(self.messages)})
        except StopIteration:
            raise asyncio.CancelledError()


class ClientTests(unittest.IsolatedAsyncioTestCase):
    async def test_client_passes_ranges_and_skips_duplicate_decisions(self):
        states = json.loads((Path(__file__).parent / "fixtures/range_model_states.json").read_text())
        socket = FakeSocket([states[0], states[0], states[1], states[2], states[3], states[3]])
        from j_poker_bot.opponent_model import _load_range_tracker
        with patch("j_poker_bot.opponent_model._load_range_tracker", side_effect=lambda pid, mode, logs: _load_range_tracker(pid, mode, False)), patch.object(bot_client, "PLAYER_ID", "hero"), patch.object(bot_client, "RECORD_RAW_LOG", False), patch.object(bot_client, "RANGE_MODEL", "on"):
            with patch.object(bot_client.websockets, "connect", return_value=socket):
                with patch.object(bot_client.OpponentTracker, "save_csv", return_value=None):
                    with patch.object(bot_client, "make_decision",
                                      return_value=Decision("call", 0, "preflop", "test", "test")) as choose:
                        with redirect_stdout(io.StringIO()), self.assertRaises(asyncio.CancelledError):
                            await bot_client.run_bot()
        actions = [message for message in socket.sent if message["type"] == "action"]
        self.assertEqual(len(actions), 2)  # Two distinct hero turns, despite duplicates.
        self.assertEqual(choose.call_count, 2)
        ranges = choose.call_args.kwargs["opponent_ranges"]
        self.assertEqual(set(ranges), {"opponent-1", "opponent-2"})
        self.assertGreater(len(set(ranges["opponent-1"].values())), 1)

    async def test_off_client_uses_uniform_ranges_and_still_saves_logs(self):
        states = json.loads((Path(__file__).parent / "fixtures/range_model_states.json").read_text())
        socket = FakeSocket(states[:1])
        with patch.object(bot_client, "PLAYER_ID", "hero"), patch.object(bot_client, "RECORD_RAW_LOG", False), patch.object(bot_client, "RANGE_MODEL", "off"):
            with patch.object(bot_client.websockets, "connect", return_value=socket):
                with patch.object(bot_client.OpponentTracker, "save_csv", return_value=None) as save:
                    with patch.object(bot_client, "make_decision",
                                      return_value=Decision("call", 0, "preflop", "test", "test")) as choose:
                        with patch("j_poker_bot.opponent_model._load_range_tracker") as model:
                            with redirect_stdout(io.StringIO()), self.assertRaises(asyncio.CancelledError):
                                await bot_client.run_bot()
                            model.assert_not_called()
        save.assert_called_once()
        self.assertIsNone(choose.call_args.kwargs["opponent_ranges"])

    async def test_client_sends_structured_raise_and_logs_diagnostics(self):
        states = json.loads((Path(__file__).parent / "fixtures/range_model_states.json").read_text())
        socket = FakeSocket(states[:1])
        decision = Decision("raise", 80, "preflop", "strong_hand_raise", "test",
                            {"method": "table"}, {"legal_action_source": "engine"})
        output = io.StringIO()
        with patch.object(bot_client, "PLAYER_ID", "hero"), \
                patch.object(bot_client, "RECORD_RAW_LOG", False), \
                patch.object(bot_client, "RANGE_MODEL", "off"), \
                patch.object(bot_client.websockets, "connect", return_value=socket), \
                patch.object(bot_client.OpponentTracker, "save_csv", return_value=None), \
                patch.object(bot_client, "make_decision", return_value=decision), \
                redirect_stdout(output), self.assertRaises(asyncio.CancelledError):
            await bot_client.run_bot()
        actions = [message for message in socket.sent if message["type"] == "action"]
        self.assertEqual(actions, [{"type": "action", "action": "raise", "amount": 80}])
        records = [line.removeprefix("Policy decision: ") for line in output.getvalue().splitlines()
                   if line.startswith("Policy decision: ")]
        self.assertEqual([json.loads(record) for record in records], [decision.to_payload()])


if __name__ == "__main__":
    unittest.main()
