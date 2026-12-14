import os
import threading
import unittest

from multimodal_assistant.contracts import Command, Event
from multimodal_assistant.router import CommandRouter, CommandStatus
from multimodal_assistant.windows_adapter import Win32WindowAdapter


class RecordingWindowApi:
    def __init__(self, owner_pid=4242, exists=True):
        self._owner_pid = owner_pid
        self.exists = exists
        self.test_window = True
        self._owner_thread_id = threading.get_ident()
        self.lease_tokens = {}
        self.titles = {}

    def is_window(self, hwnd):
        return self.exists and hwnd == 7001

    def get_owner_pid(self, hwnd):
        return self._owner_pid

    def get_owner_thread_id(self, hwnd):
        return self._owner_thread_id

    def get_current_thread_id(self):
        return threading.get_ident()

    def is_test_window(self, hwnd):
        return self.test_window and hwnd == 7001

    def bind_lease(self, hwnd, token):
        self.lease_tokens[hwnd] = token
        return True

    def has_lease(self, hwnd, token):
        return self.lease_tokens.get(hwnd) == token

    def set_title(self, hwnd, title):
        self.titles[hwnd] = title
        return True


class SafeRouterTests(unittest.TestCase):
    def setUp(self):
        self.api = RecordingWindowApi()
        self.api._owner_pid = os.getpid()
        self.adapter = Win32WindowAdapter(self.api)
        self.lease = self.adapter.register_test_window(7001)
        self.now = 100.0
        self.router = CommandRouter(
            self.lease,
            self.adapter,
            clock=lambda: self.now,
        )

    def command(self, **changes):
        values = {
            "command_id": "cmd-1",
            "action": "set_test_window_caption",
            "target_id": self.lease.target_id,
            "issued_at": self.now,
            "caption": "T02 reversible marker",
        }
        values.update(changes)
        return Command(**values)

    def test_dry_run_is_default_and_does_not_touch_window(self):
        self.router.submit(self.command())

        result = self.router.process_pending()[0]

        self.assertEqual(result.status, CommandStatus.DRY_RUN)
        self.assertIsNone(result.observed_state)
        self.assertEqual(self.api.titles, {})

    def test_closed_allowlist_rejects_unlisted_action(self):
        self.router.submit(self.command(action="launch_shell"))

        result = self.router.process_pending()[0]

        self.assertEqual(result.status, CommandStatus.REJECTED)
        self.assertEqual(self.api.titles, {})

    def test_foreign_target_id_is_rejected(self):
        self.router.submit(self.command(target_id="user-window"))

        result = self.router.process_pending()[0]

        self.assertEqual(result.status, CommandStatus.REJECTED)
        self.assertEqual(self.api.titles, {})

    def test_stale_command_is_rejected(self):
        self.router.submit(self.command(issued_at=90.0))

        result = self.router.process_pending()[0]

        self.assertEqual(result.status, CommandStatus.REJECTED)
        self.assertEqual(self.api.titles, {})

    def test_emergency_disable_clears_pending_and_latches_off(self):
        self.router.submit(self.command())

        self.router.emergency_disable()
        pending_results = self.router.process_pending()
        later_submit = self.router.submit(self.command(command_id="cmd-2"))

        self.assertEqual(pending_results, [])
        self.assertEqual(later_submit.status, CommandStatus.DISABLED)
        self.assertEqual(self.api.titles, {})

    def test_emergency_disable_prevents_next_queued_action(self):
        router = CommandRouter(
            self.lease,
            self.adapter,
            dry_run=False,
            clock=lambda: self.now,
        )
        router.submit(self.command(command_id="cmd-1", caption="first"))
        router.submit(self.command(command_id="cmd-2", caption="must not run"))

        first_result = router.process_pending()[0]
        router.emergency_disable()
        remaining_results = router.process_pending()

        self.assertEqual(first_result.status, CommandStatus.SUCCEEDED)
        self.assertEqual(remaining_results, [])
        self.assertEqual(self.api.titles, {7001: "first"})

    def test_enabled_non_dry_run_changes_only_the_leased_owned_window(self):
        router = CommandRouter(
            self.lease,
            self.adapter,
            dry_run=False,
            clock=lambda: self.now,
        )
        router.submit(self.command())

        result = router.process_pending()[0]

        self.assertEqual(result.status, CommandStatus.SUCCEEDED)
        self.assertIsNone(result.observed_state)
        self.assertEqual(self.api.titles, {7001: "T02 reversible marker"})

    def test_adapter_rejects_window_owned_by_another_process(self):
        self.api._owner_pid = 9000

        result = self.adapter.set_test_window_caption(self.lease, "unsafe")

        self.assertFalse(result)
        self.assertEqual(self.api.titles, {})

    def test_adapter_rejects_window_from_another_thread_when_leasing(self):
        self.api._owner_thread_id += 5000

        with self.assertRaises(ValueError):
            self.adapter.register_test_window(7001)

    def test_adapter_rejects_window_if_owner_thread_does_not_match_lease_thread(self):
        self.api._owner_thread_id += 5000

        result = self.adapter.set_test_window_caption(self.lease, "wrong HWND thread")

        self.assertFalse(result)
        self.assertEqual(self.api.titles, {})

    def test_adapter_rejects_a_window_that_no_longer_exists(self):
        self.api.exists = False

        result = self.adapter.set_test_window_caption(self.lease, "stale")

        self.assertFalse(result)
        self.assertEqual(self.api.titles, {})

    def test_adapter_will_issue_a_lease_only_for_a_test_window(self):
        self.api.test_window = False

        with self.assertRaises(ValueError):
            self.adapter.register_test_window(7001)

    def test_adapter_rejects_a_lease_after_the_window_token_changes(self):
        self.api.lease_tokens[7001] = "new-window-generation"

        result = self.adapter.set_test_window_caption(self.lease, "stale lease")

        self.assertFalse(result)
        self.assertEqual(self.api.titles, {})

    def test_adapter_rejects_caption_execution_from_a_non_owner_thread(self):
        outcome = []
        worker = threading.Thread(
            target=lambda: outcome.append(
                self.adapter.set_test_window_caption(self.lease, "wrong thread")
            )
        )

        worker.start()
        worker.join(timeout=2.0)

        self.assertFalse(worker.is_alive())
        self.assertEqual(outcome, [False])
        self.assertEqual(self.api.titles, {})

    def test_event_slots_are_read_only_after_contract_creation(self):
        original = {"target": {"name": "owned-test"}}
        event = Event(
            event_id="event-1",
            source="test",
            type="intent",
            intent="set_test_window_caption",
            slots=original,
            timestamp=1.0,
        )
        original["new"] = "mutation"

        with self.assertRaises(TypeError):
            event.slots["new"] = "blocked"
        self.assertNotIn("new", event.slots)

    def test_contracts_reject_non_finite_timestamps_and_confidence(self):
        with self.assertRaises(ValueError):
            self.command(issued_at=float("nan"))
        with self.assertRaises(ValueError):
            Event("e", "test", "intent", "x", timestamp=float("inf"))
        with self.assertRaises(ValueError):
            Event("e", "test", "intent", "x", confidence=float("nan"))


if __name__ == "__main__":
    unittest.main()
