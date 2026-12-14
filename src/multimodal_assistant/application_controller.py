"""Small application-level fusion and emergency-stop coordinator.

All calls are intended to be serialized by the Tk owner thread. The controller
stages at most one action for a short cross-source grouping window; it does not
add a worker or an unbounded event queue.
"""

from dataclasses import dataclass
import math
import sqlite3
import threading
import time
from typing import Callable

from .contracts import Command, CommandResult, CommandStatus, TargetLease
from .gesture_pipeline import GestureFramePipeline
from .gestures import GestureIntent, GestureIntentKind, ScrollDirection
from .router import CommandRouter
from .scroll_surface import AppOwnedScrollSurface
from .text_command_parser import EgyptianTextCommandParser
from .voice_memory import parse_teaching_request, normalized as memory_normalized, safe_alias, COMMANDS
from .natural_intent import canonical_phrase, needs_scroll_direction, scroll_direction_reply
from .personality import DEFAULT, preference_request, social_reply


@dataclass(frozen=True)
class ApplicationEventResult:
    kind: str
    message: str
    command_result: CommandResult | None = None


@dataclass(frozen=True)
class _PendingAction:
    action: str
    delta: int
    source: str
    issued_at: float
    target_id: str | None = None


@dataclass(frozen=True)
class _MemoryProposal:
    phrase: str
    command: str
    expires_at: float
    kind: str = "alias"
    requires_readback: bool = False
    audible: bool = False


class ApplicationController:
    """Fuse exact scroll intents and latch the router before source teardown."""

    _ALLOWED_SOURCES = frozenset({"gesture", "audio", "wav", "typed"})
    _GESTURE_MODES = frozenset({"scroll", "navigation", "zoom"})

    def __init__(
        self,
        target: TargetLease,
        router: CommandRouter,
        surface: AppOwnedScrollSurface,
        gesture_pipeline: GestureFramePipeline,
        *,
        clock: Callable[[], float] = time.monotonic,
        fusion_window_seconds: float = 0.25,
        source_stoppers: tuple[Callable[[], object], ...] = (),
        target_selector: Callable[[float, float], str | None] | None = None,
        desktop=None,
        memory=None,
        chat_enabled=False,
    ) -> None:
        if not math.isfinite(fusion_window_seconds) or fusion_window_seconds < 0:
            raise ValueError("fusion window must be finite and non-negative")
        self.desktop = desktop
        self.memory = memory
        self.chat_enabled = bool(chat_enabled)
        self.chat_epoch = 0
        self.chat_request = None
        self._semantic_action = None
        self.personality = DEFAULT
        self.personality_error = False
        if memory is not None:
            try: self.personality = memory.personality()
            except (OSError, ValueError, sqlite3.Error): self.personality_error = True
        self._target = target
        self._router = router
        self._surface = surface
        self._gesture_pipeline = gesture_pipeline
        self._clock = clock
        self._fusion_window = fusion_window_seconds
        self._parser = EgyptianTextCommandParser()
        self._pending: _PendingAction | None = None
        self._clarification_options: tuple[_PendingAction, _PendingAction] | None = None
        self._clarification_at: float | None = None
        self._gesture_mode = "scroll"
        self._sequence = 0
        self._source_stoppers = source_stoppers
        self._target_selector = target_selector
        self._hybrid_targeting = False
        self._selected_target_id: str | None = None
        self._selected_target_at: float | None = None
        self._stopped = False
        self._audio_generation = 0
        self._memory_proposal = None
        self._correction_candidate = None
        self._lock = threading.RLock()

    @property
    def stopped(self) -> bool:
        with self._lock:
            return self._stopped

    @property
    def pending_action(self) -> str | None:
        with self._lock:
            return None if self._pending is None else self._pending.action

    @property
    def clarification_options(self) -> tuple[_PendingAction, _PendingAction] | None:
        with self._lock:
            self._expire_clarification()
            return self._clarification_options

    @property
    def gesture_mode(self) -> str:
        with self._lock:
            return self._gesture_mode

    @property
    def hybrid_targeting(self) -> bool:
        with self._lock:
            return self._hybrid_targeting

    @property
    def selected_target_id(self) -> str | None:
        with self._lock:
            return self._fresh_selected_target()

    def set_hybrid_targeting(self, enabled: bool) -> bool:
        if not isinstance(enabled, bool):
            return False
        with self._lock:
            if self._stopped:
                return False
            self._audio_generation += 1
            self._correction_candidate = None
            self._memory_proposal = None
            self._hybrid_targeting = enabled
            self._pending = self._clarification_options = self._clarification_at = None
            if self.desktop is not None:
                self.desktop.reset_transient()
            self._clear_selected_target()
            return True

    def set_desktop_enabled(self, enabled: bool) -> bool:
        with self._lock:
            if self._stopped or self.desktop is None or not self.desktop.enable(enabled):
                return False
            self._audio_generation += 1
            self._correction_candidate = None
            self._memory_proposal = None
            self._pending = self._clarification_options = self._clarification_at = None
            self._clear_selected_target()
            if not enabled:
                self._gesture_mode = "scroll"
            return True

    def set_gesture_mode(self, mode: str) -> bool:
        with self._lock:
            if self._stopped or (mode not in self._GESTURE_MODES and not (mode == "context" and self.desktop and self.desktop.enabled)):
                return False
            if mode != self._gesture_mode:
                self._audio_generation += 1
                self._correction_candidate = None
                self._memory_proposal = None
                self.cancel_gesture_input()
            self._gesture_mode = mode
            return True

    def cancel_gesture_input(self, *, clear_selection=True):
        with self._lock:
            if self._pending and (self._pending.source == "gesture" or (clear_selection and self._pending.target_id is not None)):
                self._pending = None
            if self._clarification_options and any(o.source == "gesture" or (clear_selection and o.target_id is not None) for o in self._clarification_options):
                self._clarification_options = self._clarification_at = None
            if clear_selection:
                self._clear_selected_target()
            if self.desktop is not None:
                self.desktop.cancel_gesture(clear_selection=clear_selection)

    def resolve_clarification(self, option_index: int) -> ApplicationEventResult:
        with self._lock:
            if self._stopped:
                return ApplicationEventResult("stopped", "router-is-emergency-disabled")
            self._expire_clarification()
            if (
                not isinstance(option_index, int)
                or isinstance(option_index, bool)
                or option_index not in (0, 1)
                or self._clarification_options is None
            ):
                return ApplicationEventResult("rejected", "no-valid-clarification-choice")
            chosen = self._clarification_options[option_index]
            if chosen.target_id is not None and self._fresh_selected_target() != chosen.target_id:
                self._clarification_options = None
                self._clarification_at = None
                return ApplicationEventResult("rejected", "gesture-target-missing-or-expired")
            self._clarification_options = None
            self._clarification_at = None
            self._pending = _PendingAction(
                chosen.action, chosen.delta, "clarification", self._clock(), chosen.target_id
            )
            return ApplicationEventResult("staged", "explicit-clarification-choice")

    def submit_gesture(self, intent: GestureIntent) -> ApplicationEventResult:
        with self._lock:
            if self._stopped:
                return ApplicationEventResult("stopped", "router-is-emergency-disabled")
            if self.desktop is not None and self.desktop.enabled:
                result = self.desktop.gesture(intent, self._gesture_mode, self._hybrid_targeting)
                return ApplicationEventResult(result.kind, result.message)
            if intent.kind == GestureIntentKind.MOVE_CURSOR and self._hybrid_targeting:
                return self._select_target_from_gesture(intent)
            if intent.kind != GestureIntentKind.SCROLL:
                return ApplicationEventResult("ignored", "gesture-not-in-current-allowlist")
            if self._hybrid_targeting:
                return ApplicationEventResult("ignored", "hybrid-mode-uses-gesture-as-target-only")
            if intent.direction == ScrollDirection.UP:
                direction = -1
            elif intent.direction == ScrollDirection.DOWN:
                direction = 1
            else:
                return ApplicationEventResult("rejected", "invalid-scroll-direction")
            if self._gesture_mode == "scroll":
                action, delta = ("scroll_up", -2) if direction < 0 else ("scroll_down", 2)
            elif self._gesture_mode == "navigation":
                action, delta = ("navigate_previous", -1) if direction < 0 else ("navigate_next", 1)
            else:
                action, delta = ("zoom_in", 10) if direction < 0 else ("zoom_out", -10)
            return self._offer(action, delta, "gesture", intent.timestamp)

    def _expire_memory(self):
        if self._correction_candidate is not None and self._clock() >= self._correction_candidate[1]:
            self._correction_candidate = None
        if self._memory_proposal is not None and self._clock() >= self._memory_proposal.expires_at:
            self._memory_proposal = None

    @property
    def memory_proposal(self):
        with self._lock:
            self._expire_memory()
            return self._memory_proposal

    @property
    def correction_pending(self):
        with self._lock:
            self._expire_memory()
            return self._correction_candidate

    def hold_dialog_for_speech(self, key, seconds):
        """Extend only the exact pending non-risky dialogue during local speech."""
        with self._lock:
            self._expire_memory()
            if self._stopped or not isinstance(seconds,(int,float)) or not 0 < seconds <= 45:
                return None
            deadline=self._clock()+seconds
            if key in ("memory_confirm","fact_confirm") and self._memory_proposal is not None:
                p=self._memory_proposal
                if (key=="fact_confirm") != (p.kind=="fact"): return None
                self._memory_proposal=_MemoryProposal(p.phrase,p.command,max(p.expires_at,deadline),p.kind,p.requires_readback,p.audible)
                return (key,self._memory_proposal)
            if key=="scroll_direction" and self._correction_candidate is not None and self._correction_candidate[0] is None:
                p=self._correction_candidate
                self._correction_candidate=(None,max(p[1],deadline),p[2])
                return (key,self._correction_candidate)
            return None

    def finish_dialog_speech(self, token, *, audible=False):
        """Refresh a matching question only; never revive an expired/consumed one."""
        with self._lock:
            self._expire_memory()
            if self._stopped or token is None:return
            key,p=token
            if key in ("memory_confirm","fact_confirm") and self._memory_proposal is p:
                self._memory_proposal=_MemoryProposal(p.phrase,p.command,self._clock()+15.,p.kind,p.requires_readback,p.audible or (p.requires_readback and audible is True))
            elif key=="scroll_direction" and self._correction_candidate is p:
                self._correction_candidate=(None,self._clock()+15.,p[2])

    def _memory_turn(self, text, source):
        """A teaching transaction is distinct from command execution and close consent."""
        self._expire_memory()
        from .voice_memory import fact_request
        fact = fact_request(text)
        value = memory_normalized(text)
        proposal = self._memory_proposal
        if value == "وقف" or (value is None and fact is None and proposal is None):
            return None
        value = value or ""
        teaching = value == "احفظ" or value.startswith("احفظ ")
        correction = next((value[len(p):] for p in ("قصدي ", "اقصد ", "كنت اقصد ") if value.startswith(p)), None)
        if proposal is None and not teaching and correction is None and fact is None:
            return None
        # WAV files are not live consent and cannot create/change persistent memory.
        if source not in ("typed", "audio"):
            return ApplicationEventResult("rejected", "memory-requires-live-or-typed-consent")
        busy = self._pending is not None or self._clarification_options is not None
        if self.desktop is not None and self.desktop.enabled:
            with self.desktop.lock:
                self.desktop._expire()
                busy = busy or any(x is not None for x in (self.desktop.pending, self.desktop.confirm, self.desktop.ask_app))
        if busy:
            self._memory_proposal = None
            if teaching or correction is not None or fact is not None:
                self._correction_candidate = None
                return ApplicationEventResult("rejected", "finish-existing-dialog-before-teaching")
            return None
        if proposal is not None:
            if proposal.kind=="fact" and proposal.requires_readback and not proposal.audible and source=="audio" and value=="احفظ المعلومة":
                return ApplicationEventResult("rejected","model-fact-requires-audible-readback-or-typed-consent")
            self._memory_proposal = None
            if proposal.kind=="fact":
                if value=="احفظ المعلومة":
                    try: self.memory.save_fact(proposal.phrase,proposal.command,confirmed=True)
                    except (ValueError,OSError,sqlite3.Error): return ApplicationEventResult("memory_failed","local-fact-save-failed")
                    return ApplicationEventResult("fact_saved","confirmed-personal-fact-saved-no-action")
                return ApplicationEventResult("memory_cancelled","fact-not-saved")
            if value == "احفظ التعبير":
                try:
                    self.memory.save(proposal.phrase, proposal.command, confirmed=True)
                except (ValueError, OSError, sqlite3.Error):
                    return ApplicationEventResult("memory_failed", "local-memory-save-failed")
                return ApplicationEventResult("memory_saved", "confirmed-alias-saved-no-action-executed")
            if value in ("لا", "الغاء", "الغي", "الغاء الحفظ"):
                return ApplicationEventResult("memory_cancelled", "alias-not-saved")
            # Do not reuse an unrelated utterance as consent or as a desktop action.
            return ApplicationEventResult("memory_cancelled", "teaching-cancelled-retry-command")
        if self.memory is None:
            return ApplicationEventResult("memory_failed", "local-memory-unavailable")
        if fact is not None:
            if self._correction_candidate is not None and self._correction_candidate[0] is None:
                return ApplicationEventResult("rejected","finish-existing-dialog-first")
            self._correction_candidate=None
            operation,key,data=fact
            if operation=="save":
                self._memory_proposal=_MemoryProposal(key,data,self._clock()+15.,"fact")
                return ApplicationEventResult("fact_proposed","confirm-personal-fact-with-save-phrase")
            try: answer=self.memory.recall_fact(key)
            except (OSError,ValueError,sqlite3.Error): return ApplicationEventResult("memory_failed","local-fact-read-failed")
            return ApplicationEventResult("fact_recalled",answer) if answer is not None else ApplicationEventResult("fact_missing","no-saved-fact-for-key")
        if correction is not None:
            candidate, self._correction_candidate = self._correction_candidate, None
            canonical = canonical_phrase(correction) or correction
            command = next((c for c in COMMANDS if memory_normalized(c) == memory_normalized(canonical)), None)
            if candidate is None or candidate[0] is None or command is None:
                return ApplicationEventResult("rejected", "no-fresh-correction-or-unsupported-command")
            pair = (candidate[0], command)
        else:
            self._correction_candidate = None
            pair = parse_teaching_request(text)
        if pair is None:
            return ApplicationEventResult("rejected", "teaching-requires-explicit-alias-and-supported-command")
        self._memory_proposal = _MemoryProposal(*pair, self._clock()+15.)
        return ApplicationEventResult("memory_proposed", "confirm-displayed-alias-with-save-phrase")

    def submit_text(
        self, text: object, *, source: str, timestamp: float | None = None
    ) -> ApplicationEventResult:
        with self._lock:
            if self._stopped:
                return ApplicationEventResult("stopped", "router-is-emergency-disabled")
            if source not in self._ALLOWED_SOURCES - {"gesture"}:
                return ApplicationEventResult("rejected", "source-not-allowlisted")
            now = self._clock()
            issued_at = now if timestamp is None else timestamp
            if (not self._parser._valid_timestamp(issued_at)
                or issued_at > now or now - issued_at > 2.0):
                return ApplicationEventResult("rejected", "invalid-or-stale-source-event")
            # Every new valid user turn invalidates an earlier conversational reply.
            self.chat_epoch += 1
            self.chat_request = None
            proposal,self._semantic_action=self._semantic_action,None
            if memory_normalized(text)=="نفذ الاقتراح":
                return self._confirm_model_action(proposal,source)
            # Learn only ordinary commands, never confirmation or clarification replies.
            self._expire_clarification()
            memory_result = self._memory_turn(text, source)
            if memory_result is not None:
                return memory_result
            request = preference_request(text)
            social = social_reply(text)
            if request is not None or social is not None:
                if source not in ("typed", "audio"):
                    return ApplicationEventResult("rejected", "personality-requires-live-or-typed-input")
                busy = self._pending is not None or self._clarification_options is not None or self._correction_candidate is not None
                if self.desktop is not None and self.desktop.enabled:
                    with self.desktop.lock:
                        self.desktop._expire()
                        busy = busy or any(x is not None for x in (self.desktop.pending, self.desktop.confirm, self.desktop.ask_app))
                if busy:
                    return ApplicationEventResult("rejected", "finish-existing-dialog-first")
                if request is not None:
                    try:
                        if self.memory is None: raise ValueError('memory unavailable')
                        self.personality = self.memory.save_personality(request, confirmed=True)
                        self.personality_error = False
                        self._audio_generation += 1
                    except (OSError, ValueError, sqlite3.Error):
                        return ApplicationEventResult("profile_failed", "invalid-or-unavailable-local-personality")
                    return ApplicationEventResult("profile_saved", "local-personality-saved-no-action-executed")
                if self.chat_enabled and social in ("hello", "thanks"):
                    # Greetings are ordinary conversation when a local model is
                    # available. Identity and wake acknowledgement stay exact.
                    self._correction_candidate = None
                    self.chat_request = (self.chat_epoch, self._audio_generation, text, "conversation")
                    return ApplicationEventResult("chat_requested", "local-social-conversation")
                return ApplicationEventResult("social", social)
            if self.chat_enabled and source in ("audio", "typed"):
                from .local_chat import question
                prompt = question(text)
                if prompt is not None:
                    busy = any(x is not None for x in (self._pending, self._clarification_options,
                        self._memory_proposal)) or (self._correction_candidate is not None and self._correction_candidate[0] is None)
                    if self.desktop is not None and self.desktop.enabled:
                        with self.desktop.lock:
                            self.desktop._expire()
                            busy = busy or any(x is not None for x in (self.desktop.pending, self.desktop.confirm, self.desktop.ask_app))
                    if busy:
                        return ApplicationEventResult("rejected", "finish-existing-dialog-first")
                    self._correction_candidate = None
                    self.chat_request = (self.chat_epoch, self._audio_generation, prompt)
                    return ApplicationEventResult("chat_requested", "local-read-only-question")
            # Consume the previous unknown phrase on any ordinary new turn.
            # Only a separate, fresh correction can propose learning it.
            previous, self._correction_candidate = self._correction_candidate, None
            expected_scroll_target = None
            original_text = text
            live = source in ("typed", "audio")
            # Do not reinterpret answers to a close/selection/fusion dialog.
            desktop = self.desktop if self.desktop is not None and self.desktop.enabled else None
            dialog_busy = self._pending is not None or self._clarification_options is not None
            if desktop is not None:
                with desktop.lock:
                    desktop._expire()
                    dialog_busy = dialog_busy or any(x is not None for x in (desktop.confirm, desktop.ask_app, desktop.pending))
            if live and not dialog_busy:
                if previous is not None and previous[0] is None:
                    value = memory_normalized(text)
                    if value in ("لا", "الغاء", "الغي", "cancel"):
                        return ApplicationEventResult("cancelled", "scroll-direction-cancelled")
                    answer = scroll_direction_reply(text)
                    if answer is not None:
                        # A direction reply must not retarget a different external window.
                        if desktop is not None and (previous[2] is None or desktop.backend.active() != previous[2]):
                            return ApplicationEventResult("rejected", "scroll-target-changed-retry")
                        expected_scroll_target = previous[2] if desktop is not None else None
                        text = answer
                if needs_scroll_direction(text):
                    if desktop is not None and self._hybrid_targeting:
                        return ApplicationEventResult("rejected", "select-target-and-give-scroll-direction")
                    target = desktop.backend.active() if desktop is not None else self._target
                    if target is None:
                        return ApplicationEventResult("rejected", "no-supported-window-or-hybrid-target")
                    self._correction_candidate = (None, self._clock()+15., target)
                    return ApplicationEventResult("direction_required", "scroll-direction-required")
            if live and self.memory is not None and self._clarification_options is None:
                if self.desktop is not None and self.desktop.enabled:
                    with self.desktop.lock:
                        self.desktop._expire()
                        if self.desktop.confirm is None and self.desktop.ask_app is None:
                            text = self.memory.resolve(text)
                else:
                    text = self.memory.resolve(text)
            # Keep the existing strict parser; normalize only complete, supported
            # natural requests, never confirmation replies or teaching phrases.
            if source in ("typed", "audio"):
                text = canonical_phrase(text) or text
            if live and not dialog_busy and self.desktop is not None and not self.desktop.enabled:
                from .desktop_control import parse_desktop
                action = parse_desktop(text)
                if action is not None and action.name in ('open', 'focus'):
                    return ApplicationEventResult('social', 'desktop_permission')
            if self.desktop is not None and self.desktop.enabled:
                event = self._parser.parse(text, timestamp=issued_at, session_id=source)
                if event is not None and event.intent == "emergency_stop_request":
                    self.stop()
                    return ApplicationEventResult("stopped", "explicit-stop-request")
                with self.desktop.lock:
                    if expected_scroll_target is not None and self.desktop.backend.active() != expected_scroll_target:
                        return ApplicationEventResult("rejected", "scroll-target-changed-retry")
                    result = self.desktop.text(text, source, self._hybrid_targeting)
                    if (expected_scroll_target is not None and result.kind == "staged"
                            and (self.desktop.pending is None or self.desktop.pending[1] != expected_scroll_target)):
                        self.desktop.pending = self.desktop.pending_cursor = None
                        return ApplicationEventResult("rejected", "scroll-target-changed-retry")
                if result.message == "unknown-desktop-command":
                    self._remember_unknown(original_text, source)
                    suggestion=self._semantic_request(original_text,source,dialog_busy)
                    if suggestion is not None:
                        with self.desktop.lock:self.desktop.last_result=type(result)(suggestion.kind,suggestion.message)
                        return suggestion
                return ApplicationEventResult(result.kind, result.message)
            self._expire_clarification()
            normalized = self._parser._normalize(text) if isinstance(text, str) and len(text) <= 64 else None
            if self._clarification_options is not None:
                if normalized in {"الغاء", "الغي", "لا", "cancel"}:
                    self._clarification_options = None
                    self._clarification_at = None
                    self._clear_selected_target()
                    return ApplicationEventResult("cancelled", "clarification-cancelled")
                if normalized in {"الاول", "الاولى", "اختار الاول", "1", "one"}:
                    return self.resolve_clarification(0)
                if normalized in {"الثاني", "التاني", "الثانية", "التانية", "اختار التاني", "2", "two"}:
                    return self.resolve_clarification(1)
            event = self._parser.parse(text, timestamp=issued_at, session_id=source)
            if event is None:
                if self._clarification_options is None:
                    self._remember_unknown(original_text, source)
                    suggestion=self._semantic_request(original_text,source,dialog_busy)
                    if suggestion is not None:return suggestion
                return ApplicationEventResult("rejected", "text-not-exactly-allowlisted")
            if event.intent == "emergency_stop_request":
                self.stop()
                return ApplicationEventResult("stopped", "explicit-stop-request", None)
            if self._clarification_options is not None:
                if normalized is not None:
                    matches = [i for i, option in enumerate(self._clarification_options)
                               if option.action == event.intent]
                    if len(matches) == 1:
                        return self.resolve_clarification(matches[0])
                return ApplicationEventResult("clarification_required", "choose-one-displayed-option")
            selected_target_id = None
            if source in {"audio", "wav"} and self._hybrid_targeting:
                selected_target_id = self._fresh_selected_target()
                if selected_target_id != self._target.target_id:
                    return ApplicationEventResult("rejected", "gesture-target-missing-or-expired")
            if event.intent == "scroll_up" and event.slots.get("direction") == "up":
                return self._offer("scroll_up", -2, source, event.timestamp, selected_target_id)
            if event.intent == "scroll_down" and event.slots.get("direction") == "down":
                return self._offer("scroll_down", 2, source, event.timestamp, selected_target_id)
            if event.intent == "navigate_next" and event.slots.get("direction") == "next":
                return self._offer("navigate_next", 1, source, event.timestamp, selected_target_id)
            if event.intent == "navigate_previous" and event.slots.get("direction") == "previous":
                return self._offer("navigate_previous", -1, source, event.timestamp, selected_target_id)
            if event.intent == "zoom_in" and event.slots.get("direction") == "in":
                return self._offer("zoom_in", 10, source, event.timestamp, selected_target_id)
            if event.intent == "zoom_out" and event.slots.get("direction") == "out":
                return self._offer("zoom_out", -10, source, event.timestamp, selected_target_id)
            return ApplicationEventResult("rejected", "intent-not-allowlisted")

    def _semantic_request(self,text,source,busy):
        if not self.chat_enabled or source not in ('audio','typed') or busy:
            return None
        from .local_chat import semantic_prompt, exact_app_proposal, learn_prompt, clean_text, MAX_QUESTION
        prompt=semantic_prompt(text)
        if prompt is not None:
            if self.desktop is not None and not self.desktop.enabled and exact_app_proposal(text) is not None:
                return ApplicationEventResult('social','desktop_permission')
            mode='semantic'
        else:
            prompt=learn_prompt(text)
            if prompt is not None and self.memory is not None:mode='learn'
            else:
                prompt=clean_text(text,MAX_QUESTION)
                mode='conversation'
        if prompt is None:return None
        # Even general unknown utterances are read-only; no model output
        # ever enters the parser or grants a target/confirmation/permission.
        self.chat_request=(self.chat_epoch,self._audio_generation,prompt,mode)
        return ApplicationEventResult('chat_requested','local-read-only-'+mode)

    def offer_model_action(self,epoch,generation,prompt,code):
        """A model may propose an app, but never execute it without fresh consent."""
        from .local_chat import semantic_prompt, SEMANTIC_CODES, target_action_evidence
        from .desktop_control import parse_desktop
        with self._lock:
            if (self._stopped or not self.chat_enabled or (epoch,generation)!=(self.chat_epoch,self._audio_generation)
                or self.desktop is None or not self.desktop.enabled or semantic_prompt(prompt) is None
                or not isinstance(code,str) or code not in SEMANTIC_CODES):return None
            phrase=SEMANTIC_CODES[code];action=parse_desktop(phrase)
            if action is None or action.name not in ('open','scroll','zoom','page'):return None
            if action.name!='open' and (self._hybrid_targeting or not target_action_evidence(code,prompt)):return None
            with self.desktop.lock:
                self.desktop._expire()
                if any(x is not None for x in (self.desktop.confirm,self.desktop.ask_app,self.desktop.pending,self._memory_proposal,self._pending,self._clarification_options)):return None
                self._correction_candidate=None
                target=None if action.name=='open' else self.desktop.backend.active()
                if action.name!='open' and target is None:return None
                self._semantic_action=(epoch,generation,self.desktop.generation,phrase,self._clock()+30,False,target)
                return 'تقصد '+phrase+'؟ قول نفذ الاقتراح.'

    def model_action_played(self,identity):
        with self._lock:
            p=self._semantic_action
            if p is not None and identity==p[:2] and identity==(self.chat_epoch,self._audio_generation) and not self._stopped:
                self._semantic_action=(*p[:4],self._clock()+20,True,p[6])

    def _confirm_model_action(self,p,source):
        if (p is None or source not in ('typed','audio') or (source=='audio' and not p[5])
            or p[:2]!=(self.chat_epoch-1,self._audio_generation) or self._clock()>p[4]
            or self.desktop is None or not self.desktop.enabled):
            return ApplicationEventResult('rejected','no-fresh-approved-app-proposal')
        with self.desktop.lock:
            self.desktop._expire()
            if p[2]!=self.desktop.generation or any(x is not None for x in (self.desktop.confirm,self.desktop.ask_app,self.desktop.pending,self._memory_proposal,self._pending,self._clarification_options)):
                return ApplicationEventResult('rejected','app-proposal-context-changed')
            if p[6] is not None and (self._hybrid_targeting or self.desktop.backend.active()!=p[6]):
                return ApplicationEventResult('rejected','proposal-window-changed')
            result=self.desktop.text(p[3],source,self._hybrid_targeting)
            if p[6] is not None and result.kind=='staged' and (self.desktop.pending is None or self.desktop.pending[1]!=p[6]):
                self.desktop.pending=self.desktop.pending_cursor=None
                return ApplicationEventResult('rejected','proposal-window-changed')
            return ApplicationEventResult(result.kind,result.message)

    def offer_model_fact(self,epoch,generation,prompt,candidate):
        """Owner-thread proposal, not persistence. Revalidate identity and data."""
        from .local_chat import validate_fact_candidate
        with self._lock:
            self._expire_memory()
            if (self._stopped or not self.chat_enabled or self.memory is None or
                (epoch,generation)!=(self.chat_epoch,self._audio_generation) or
                self._pending is not None or self._clarification_options is not None or
                self._memory_proposal is not None or
                (self._correction_candidate is not None and self._correction_candidate[0] is None)):
                return False
            if self.desktop is not None and self.desktop.enabled:
                with self.desktop.lock:
                    self.desktop._expire()
                    if any(x is not None for x in (self.desktop.confirm,self.desktop.ask_app,self.desktop.pending)):return False
            if not isinstance(candidate,tuple) or len(candidate)!=2:return False
            valid=validate_fact_candidate(dict(zip(('key','value'),candidate)),prompt)
            if valid is None:return False
            self._correction_candidate=None
            self._memory_proposal=_MemoryProposal(valid[0],valid[1],self._clock()+15.,'fact',True,False)
            return True

    def _remember_unknown(self, text, source):
        # Ephemeral, never persisted before an explicit correction AND consent.
        if self.memory is not None and source in ("typed", "audio") and self._pending is None:
            alias = safe_alias(text)
            if alias is not None:
                self._correction_candidate = (alias, self._clock()+15.)

    def audio_context(self):
        """Capture dialog identity and mode at utterance start, not decode end."""
        with self._lock:
            self._expire_clarification()
            self._expire_memory()
            desktop = self.desktop
            if desktop is not None and desktop.enabled:
                with desktop.lock:
                    desktop._expire()
                    return (self._audio_generation, desktop.generation,
                            desktop.confirm, desktop.ask_app, self._memory_proposal, self._correction_candidate, self._semantic_action)
            return (self._audio_generation, None, self._clarification_options, None, self._memory_proposal, self._correction_candidate, self._semantic_action)

    def dispatch_captured_audio(self, text, *, timestamp, context, source="audio"):
        """Never apply a recorded reply to a newly created dialog or mode."""
        with self._lock:
            # Emergency stop remains available regardless of dialog changes.
            event = self._parser.parse(text, timestamp=timestamp, session_id=source)
            if event is not None and event.intent == "emergency_stop_request":
                return self.submit_text(text, source=source, timestamp=timestamp)
            current = self.audio_context()
            if (not isinstance(context, tuple) or len(context) != len(current)
                    or current[:2] != context[:2] or current[2] is not context[2]
                    or current[3] is not context[3] or current[4] is not context[4]
                    or current[5] is not context[5] or current[6] is not context[6]):
                return ApplicationEventResult("rejected", "audio-context-changed-retry")
            return self.submit_text(text, source=source, timestamp=timestamp)

    def dispatch(self, text: object, *, timestamp: float) -> ApplicationEventResult:
        """Vosk dispatcher contract; the complete transcript remains exact-match only."""
        return self.submit_text(text, source="audio", timestamp=timestamp)

    def _offer(
        self, action: str, delta: int, source: str, issued_at: float,
        target_id: str | None = None,
    ) -> ApplicationEventResult:
        with self._lock:
            if self._stopped:
                return ApplicationEventResult("stopped", "router-is-emergency-disabled")
            self._expire_clarification()
            if self._clarification_options is not None:
                return ApplicationEventResult("clarification_required", "choose-one-displayed-option")
            now = self._clock()
            if (
                source not in self._ALLOWED_SOURCES
                or not isinstance(issued_at, (int, float))
                or isinstance(issued_at, bool)
                or not math.isfinite(issued_at)
                or issued_at < 0
                or issued_at > now
                or now - issued_at > 2.0
            ):
                return ApplicationEventResult("rejected", "invalid-or-stale-source-event")
            if self._pending is None:
                self._pending = _PendingAction(action, delta, source, issued_at, target_id)
                return ApplicationEventResult("staged", "awaiting-cross-source-group-window")
            if now - self._pending.issued_at > self._fusion_window:
                # The old action has expired but the UI tick has not run yet. Keep
                # the new event separate and let tick execute the earlier action.
                return ApplicationEventResult("busy", "previous-action-awaits-router-tick")
            previous = self._pending
            if previous.action == action:
                return ApplicationEventResult("duplicate", "same-action-within-fusion-window")
            self._pending = None
            self._clarification_options = (
                previous, _PendingAction(action, delta, source, issued_at, target_id)
            )
            self._clarification_at = now
            return ApplicationEventResult("clarification_required", "conflicting-actions-in-fusion-window")

    def _expire_clarification(self) -> None:
        if self._clarification_at is not None and self._clock() - self._clarification_at > 15:
            self._clarification_options = None
            self._clarification_at = None
            self._clear_selected_target()

    def tick(self) -> list[CommandResult]:
        with self._lock:
            if self._stopped:
                return []
            self._expire_clarification()
            now = self._clock()
            if self._pending is not None and now - self._pending.issued_at >= self._fusion_window:
                pending = self._pending
                self._pending = None
                if pending.target_id is not None and self._fresh_selected_target() != pending.target_id:
                    self._clear_selected_target()
                    self._sequence += 1
                    return [CommandResult(
                        command_id=f"app-target-{self._sequence}",
                        status=CommandStatus.REJECTED,
                        reason="gesture-target-missing-or-expired",
                    )]
                self._sequence += 1
                if pending.action.startswith("scroll_"):
                    action = "scroll_by"
                    payload = {"scroll_delta": pending.delta}
                elif pending.action.startswith("navigate_"):
                    action = "navigate_by"
                    payload = {"navigation_delta": pending.delta}
                else:
                    action = "zoom_by"
                    payload = {"zoom_delta": pending.delta}
                submitted = self._router.submit(Command(
                    command_id=f"app-scroll-{self._sequence}",
                    action=action,
                    target_id=self._target.target_id,
                    issued_at=pending.issued_at,
                    **payload,
                ))
                if submitted.status != CommandStatus.QUEUED:
                    self._clear_selected_target()
                    return [submitted]
                results = self._router.process_pending()
                if pending.target_id is not None:
                    self._clear_selected_target()
                return results
            return self._router.process_pending()

    def stop(self) -> ApplicationEventResult:
        with self._lock:
            if self._stopped:
                return ApplicationEventResult("stopped", "already-stopped")
            self._stopped = True
            self.chat_epoch += 1
            self.chat_request = None
            self._semantic_action = None
            self._correction_candidate = None
            self._memory_proposal = None
            if self.desktop is not None:
                self.desktop.stop()
            self._pending = None
            self._clarification_options = None
            self._clarification_at = None
            self._clear_selected_target()
            # Close the only command gate before asking any producer to tear down.
            self._router.emergency_disable()
            clean = True
            pending = False
            for stopper in self._source_stoppers:
                try:
                    result = stopper()
                    clean = clean and result is not False
                    pending = pending or result == "pending"
                except Exception:
                    clean = False
            try:
                clean = self._gesture_pipeline.pause() and clean
            except Exception:
                clean = False
            message = (
                "stop-latched-resource-release-pending" if pending and clean
                else "sources-released" if clean
                else "stop-latched-resource-cleanup-failed"
            )
            return ApplicationEventResult("stopped", message)

    def read_surface_position(self) -> int | None:
        return self._surface.read_position(self._target)

    def _select_target_from_gesture(self, intent: GestureIntent) -> ApplicationEventResult:
        x, y = intent.x, intent.y
        now = self._clock()
        if (not self._parser._valid_timestamp(intent.timestamp) or not 0 <= now-intent.timestamp <= .5):
            self._clear_selected_target()
            return ApplicationEventResult("target_rejected", "stale-gesture-target")
        if (
            self._target_selector is None
            or not isinstance(x, (int, float)) or isinstance(x, bool)
            or not isinstance(y, (int, float)) or isinstance(y, bool)
            or not math.isfinite(x) or not math.isfinite(y)
            or not 0.0 <= x <= 1.0 or not 0.0 <= y <= 1.0
        ):
            self._clear_selected_target()
            return ApplicationEventResult("target_rejected", "gesture-target-unavailable")
        try:
            selected = self._target_selector(float(x), float(y))
        except Exception:
            selected = None
        if selected != self._target.target_id:
            self._clear_selected_target()
            return ApplicationEventResult("target_rejected", "gesture-target-not-unique-or-allowed")
        self._selected_target_id = selected
        self._selected_target_at = self._clock()
        return ApplicationEventResult("target_selected", "app-owned-target-selected")

    def _fresh_selected_target(self) -> str | None:
        if self._selected_target_id is None or self._selected_target_at is None:
            return None
        age = self._clock() - self._selected_target_at
        if age < 0 or age > 2.0:
            self._clear_selected_target()
            return None
        return self._selected_target_id

    def _clear_selected_target(self) -> None:
        self._selected_target_id = None
        self._selected_target_at = None
