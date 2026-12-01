"""Verify shutdown behavior without launching processes or requiring Windows."""
import signal
import subprocess
import unittest
from unittest.mock import Mock, patch

from feature.opponent_model.creating_bot import run_training_games as runner


class TrainingShutdown(unittest.TestCase):
    def test_completed_process_is_left_alone(self):
        process = Mock()
        process.poll.return_value = 0
        runner.stop_process(process)
        process.terminate.assert_not_called()
        process.send_signal.assert_not_called()
        process.wait.assert_not_called()

    def test_windows_uses_terminate_instead_of_unsupported_sigint(self):
        process = Mock()
        process.poll.return_value = None
        with patch.object(runner.os, "name", "nt"):
            runner.stop_process(process)
        process.terminate.assert_called_once_with()
        process.send_signal.assert_not_called()
        process.wait.assert_called_once_with(15)

    def test_posix_keeps_graceful_interrupt(self):
        process = Mock()
        process.poll.return_value = None
        with patch.object(runner.os, "name", "posix"):
            runner.stop_process(process)
        process.send_signal.assert_called_once_with(signal.SIGINT)
        process.terminate.assert_not_called()
        process.wait.assert_called_once_with(15)

    def test_unresponsive_process_is_killed_after_timeout(self):
        process = Mock()
        process.poll.return_value = None
        process.wait.side_effect = [subprocess.TimeoutExpired("test", 3), None]
        with patch.object(runner.os, "name", "nt"):
            runner.stop_process(process, timeout=3)
        process.kill.assert_called_once_with()
        self.assertEqual(process.wait.call_count, 2)
