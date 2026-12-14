"""Opt-in, bounded desktop commands. No shell or arbitrary executable input."""
from __future__ import annotations
from dataclasses import dataclass
import math
import threading
import time
from .text_command_parser import EgyptianTextCommandParser

APPS = ("notepad", "calculator", "explorer", "chrome", "edge", "powerpoint", "vlc")
APP_WORDS = {
    "notepad": ("المفكرة", "النوت باد", "notepad"),
    "calculator": ("الالة الحاسبة", "الحاسبة", "calculator"),
    "explorer": ("الملفات", "مستكشف الملفات", "ماي كومبيوتر", "ماي كمبيوتر", "explorer"),
    "chrome": ("كروم", "جوجل كروم", "المتصفح", "chrome"),
    "edge": ("ايدج", "edge"),
    "powerpoint": ("الباوربوينت", "باوربوينت", "powerpoint"),
    "vlc": ("مشغل الفيديو", "في ال سي", "vlc"),
}
@dataclass(frozen=True)
class DesktopAction:
    name: str
    value: object = None

@dataclass(frozen=True)
class DesktopResult:
    kind: str
    message: str

PHRASES = {}
def _add(name, value, *phrases):
    for phrase in phrases:
        PHRASES[EgyptianTextCommandParser._normalize(phrase).casefold()] = DesktopAction(name, value)

_add("scroll", -2, "اطلع", "اطلع فوق", "اسكرول لفوق", "scroll up")
_add("scroll", 2, "انزل", "انزل تحت", "اسكرول لتحت", "scroll down")
_add("zoom", 1, "كبر", "زوم ان", "zoom in")
_add("zoom", -1, "صغر", "زوم اوت", "zoom out")
_add("page", 1, "الصفحة التالية", "السلايد اللي بعده", "السلايد اللي بعد كده", "الشريحة التالية", "التالي", "next slide")
_add("page", -1, "الصفحة السابقة", "السلايد اللي قبله", "الشريحة السابقة", "السابق", "previous slide")
# VLC's generic Space shortcut toggles playback. Do not translate a
# directional command into a toggle without observing playback state.
_add("media", None, "تشغيل او ايقاف الفيديو", "بدل تشغيل الفيديو", "play pause", "toggle playback")
_add("media_play", None, "شغل الفيديو", "كمل الفيديو", "play video")
_add("media_pause", None, "وقف الفيديو", "اوقف الفيديو", "pause video")
_add("click", None, "اضغط", "اضغط هنا", "كليك", "click")
_add("relative", (1,0), "حرك الماوس يمين", "حرك المؤشر لليمين", "حرك الماوس لليمين")
_add("relative", (-1,0), "حرك الماوس شمال", "حرك المؤشر للشمال", "حرك الماوس للشمال")
_add("zoom", 1, "كبر دي", "كبر هنا", "تكبير")
_add("zoom", -1, "صغر دي", "تصغير")
_add("switch", None, "النافذة التالية", "بدل النافذة", "switch window")
_add("close", None, "اقفل", "اقفل البرنامج", "اقفل دي", "close window")
for value, phrases in {
    (1,0): ("يمين", "حرك المؤشر يمين", "move right"),
    (-1,0): ("شمال", "حرك المؤشر شمال", "move left"),
    (0,-1): ("حرك المؤشر فوق", "حرك الماوس فوق", "حرك المؤشر لفوق", "move up"),
    (0,1): ("حرك المؤشر تحت", "حرك الماوس تحت", "حرك المؤشر لتحت", "move down"),
}.items():
    _add("relative", value, *phrases)
for n, words in enumerate(("واحد","اتنين","تلاتة","اربعة","خمسة","ستة","سبعة","تمانية","تسعة"), 1):
    _add("grid", n, f"مربع {words}", f"grid {n}", f"مربع {n}")
for app, words in APP_WORDS.items():
    for word in words:
        for prefix, action in (("افتح ", "open"), ("شغل ", "open"), ("انتقل الى ", "focus"),
                               ("روح ل ", "focus"), ("open ", "open"), ("focus ", "focus")):
            _add(action, app, prefix+word)
PALETTE = tuple([DesktopAction("open", app) for app in APPS] +
                [DesktopAction("switch"), DesktopAction("close"), DesktopAction("zoom",1),
                 DesktopAction("zoom",-1), DesktopAction("page",1), DesktopAction("page",-1),
                 DesktopAction("media")])
def parse_desktop(text):
    if not isinstance(text, str) or len(text)>64:
        return None
    normalized = EgyptianTextCommandParser._normalize(text)
    return PHRASES.get(normalized.casefold()) if normalized is not None else None

class DesktopSession:
    """One pending action, a foreground lease, explicit close confirmation.
    Only pump() performs desktop effects, on the UI thread.
    """
    def __init__(self, backend, clock=time.monotonic):
        self.backend, self.clock = backend, clock
        self.lock = threading.RLock()
        self.enabled = False
        self.stopped = False
        self.pending = None
        self.pending_cursor = None
        self.confirm = None
        self.confirm_source = None
        self.ask_app = None
        self.selected = None
        self.selected_cursor = None
        self.palette = False
        self.index = 0
        self.last_move = -1000.0
        self.confirm_gesture = False
        self.mirror = True
        self.margin = .10
        self.last_result = DesktopResult("idle", "Desktop control off")
        self.generation = 0

    def set_calibration(self, margin, mirror):
        if isinstance(margin, bool) or not isinstance(margin,(int,float)) or not math.isfinite(margin) or not 0<=margin<=.25:
            return False
        if not isinstance(mirror,bool):
            return False
        with self.lock:
            self.reset_transient()
            self.margin, self.mirror = float(margin), mirror
            self.last_move = -1000.0
        return True

    def reset_transient(self):
        """Clear all pending target/dialogue state on a mode change."""
        with self.lock:
            self.generation += 1
            cancel=getattr(self.backend,"cancel_observation",None)
            if callable(cancel):
                try: cancel()
                except Exception: pass # never let optional readback block emergency cleanup
            self.pending = self.pending_cursor = self.confirm = self.confirm_source = None
            self.selected = self.selected_cursor = self.ask_app = None
            self.palette = self.confirm_gesture = False
            self.last_move = -1000.0

    def enable(self, enabled):
        with self.lock:
            if self.stopped or (enabled and not self.backend.available):
                return False
            self.enabled = bool(enabled)
            self.reset_transient()
            return True

    def stop(self):
        with self.lock:
            self.stopped = True
            self.enabled = False
            self.reset_transient()

    def cancel_gesture(self, *, clear_selection=True):
        with self.lock:
            if self.pending and (self.pending[3] in ("gesture","hybrid-point","gesture-confirmation")
                                 or (clear_selection and self.pending[3] in ("hybrid-audio","hybrid-wav","hybrid-confirmation"))):
                self.pending = self.pending_cursor = None
            if clear_selection:
                self.selected = self.selected_cursor = None
                self.palette = False
            if self.confirm_source == "gesture" or (clear_selection and self.confirm_source in ("hybrid-audio","hybrid-wav")):
                self.confirm = self.confirm_source = None
            self.confirm_gesture = False

    def _result(self, kind, message):
        self.last_result = DesktopResult(kind, message)
        return self.last_result

    def _expire(self):
        now = self.clock()
        if self.ask_app and now > self.ask_app[1]:
            self.ask_app = None
        if self.confirm and now > self.confirm[2]:
            self.confirm = self.confirm_source = None
            self.confirm_gesture = False
        if self.selected and now > self.selected[1]:
            self.selected = self.selected_cursor = None

    def _offer(self, action, source, hybrid=False):
        self._expire()
        if not self.enabled or self.stopped:
            return self._result("rejected", "desktop-disabled")
        if self.pending is not None:
            if action.name != "move" and self.pending[0].name == "move" and source in ("audio","wav","typed"):
                # A fresh spoken action takes priority over queued pointer jitter.
                # It may use only the last observed successful target/position.
                self.pending = self.pending_cursor = None
            else:
                return self._result("busy", "desktop-command-pending")
        if self.confirm is not None:
            return self._result("clarification_required", "confirm-close-or-cancel")
        if self.palette and source != "gesture":
            self.palette = False
        if action.name in ("media_play", "media_pause"):
            supports=getattr(self.backend,"media_available",None)
            if not callable(supports) or not supports():
                return self._result("clarification_required", "playback-state-unknown-use-explicit-toggle")
            if source not in ("typed","audio") or hybrid:
                return self._result("rejected","directional-playback-requires-live-or-typed-foreground-request")
        if action.name == "open_registered" and source not in ("typed", "audio"):
            return self._result("rejected", "approved-app-requires-live-or-typed-request")
        effective_source = "hybrid-"+source if hybrid and source in ("audio","wav") else source
        target = None
        if action.name not in ("open", "focus", "switch", "open_registered"):
            target = self.selected[0] if hybrid and self.selected else (
                None if hybrid else self.backend.active())
            if target is None:
                return self._result("rejected", "no-supported-window-or-hybrid-target")
            if action.name in ("media_play","media_pause") and target.app!="vlc":
                return self._result("rejected","directional-playback-requires-vlc")
            if action.name == "close":
                self.confirm = (action, target, self.clock()+15)
                self.confirm_source = effective_source
                self.confirm_gesture = False
                if hybrid: self.selected = self.selected_cursor = None
                return self._result("clarification_required", "confirm-close-or-cancel")
        self.pending = (action, target, self.clock(), effective_source)
        self.pending_cursor = self.selected_cursor if hybrid and action.name in ("click","scroll") else None
        if hybrid: self.selected = self.selected_cursor = None
        return self._result("staged", action.name)

    def text(self, text, source, hybrid=False):
        with self.lock:
            self._expire()
            if not self.enabled or self.stopped:
                return self._result("rejected", "desktop-disabled")
            normalized = EgyptianTextCommandParser._normalize(text) if isinstance(text,str) and len(text)<=64 else None
            if self.confirm is not None:
                if normalized in ("لا","الغاء","الغي","cancel","no"):
                    self.confirm = self.confirm_source = None
                    self.confirm_gesture = False
                    return self._result("cancelled", "close-cancelled")
                if normalized in ("ايوه","نعم","اه","اكد","yes","confirm"):
                    return self.choose_close(True, source=source)
                return self._result("clarification_required", "confirm-close-or-cancel")
            if self.ask_app is not None:
                if normalized in ("لا","الغاء","الغي","cancel"):
                    self.ask_app=None
                    return self._result("cancelled","app-choice-cancelled")
                app=next((app for app,words in APP_WORDS.items() if normalized is not None and normalized.casefold() in {EgyptianTextCommandParser._normalize(word).casefold() for word in words}),None)
                if app is None:
                    registry=getattr(self.backend,"approved_apps",None)
                    if self.ask_app[0]=="open" and source in ("typed","audio") and registry is not None:
                        from .approved_apps import LaunchApproval
                        approved=registry.request(text)
                        if isinstance(approved,LaunchApproval):
                            self.ask_app=None
                            return self._offer(DesktopAction("open_registered",approved),source)
                    return self._result("clarification_required","choose-app")
                name,_=self.ask_app; self.ask_app=None
                return self._offer(DesktopAction(name,app),source)
            if normalized in ("افتح","افتح برنامج","شغل برنامج","open","انتقل","focus"):
                if self.pending is not None:
                    return self._result("busy","desktop-command-pending")
                self.ask_app=("focus" if normalized in ("انتقل","focus") else "open",self.clock()+15)
                return self._result("clarification_required","choose-app")
            if normalized in ("القائمة","افتح القائمة","palette"):
                self.palette = not self.palette
                return self._result("palette", "palette-open" if self.palette else "palette-closed")
            action = parse_desktop(text)
            if action is None and source in ("typed", "audio"):
                from .natural_intent import requested_app_name
                name = requested_app_name(text)
                registry = getattr(self.backend, "approved_apps", None)
                if name is not None and registry is not None:
                    from .approved_apps import LaunchApproval
                    approved = registry.request(name)
                    if isinstance(approved,LaunchApproval):
                        action=DesktopAction("open_registered",approved)
            if action is None:
                return self._result("rejected", "unknown-desktop-command")
            return self._offer(action, source, hybrid and source in ("audio","wav"))

    def choose_close(self, yes, *, source="confirmation"):
        with self.lock:
            self._expire()
            if not self.enabled or self.stopped or not self.confirm or self.pending:
                return self._result("rejected", "no-close-confirmation")
            # A recorded file is test input, never live consent for a risky
            # effect. Cancellation is safe; keep the prompt for live consent.
            if yes and source not in ("typed", "audio", "gesture", "confirmation"):
                return self._result("rejected", "close-requires-live-or-typed-consent")
            action, target, _ = self.confirm
            original_source = self.confirm_source
            self.confirm = self.confirm_source = None
            self.confirm_gesture = False
            if not yes:
                return self._result("cancelled", "close-cancelled")
            confirmation_source = ("gesture-confirmation" if source=="gesture" or original_source=="gesture" else
                                   "hybrid-confirmation" if original_source in ("hybrid-audio","hybrid-wav") else "confirmation")
            self.pending = (action, target, self.clock(), confirmation_source)
            self.pending_cursor = None
            return self._result("staged", "close-confirmed")

    def gesture(self, intent, mode, hybrid=False):
        from .gestures import GestureIntentKind, ScrollDirection
        with self.lock:
            self._expire()
            now = self.clock()
            if not self.enabled or self.stopped or not isinstance(intent.timestamp,(int,float)) or isinstance(intent.timestamp,bool) or not math.isfinite(intent.timestamp) or not 0<=now-intent.timestamp<=0.5:
                return self._result("rejected","stale-or-disabled-gesture")
            if self.ask_app is not None:
                return self._result("clarification_required","choose-app")
            if self.confirm:
                # Scroll down selects YES, a separate pinch commits; up cancels.
                if now >= self.confirm[2]-14.0:
                    if intent.kind == GestureIntentKind.SCROLL:
                        if intent.direction == ScrollDirection.UP:
                            return self.choose_close(False, source="gesture")
                        if intent.direction == ScrollDirection.DOWN:
                            self.confirm_gesture = True
                            return self._result("clarification_required","pinch-to-confirm-close")
                    if intent.kind == GestureIntentKind.LEFT_CLICK and self.confirm_gesture:
                        return self.choose_close(True, source="gesture")
                return self._result("clarification_required","confirm-close-or-cancel")
            if intent.kind == GestureIntentKind.PALETTE:
                self.palette = not self.palette
                return self._result("palette","palette-open" if self.palette else "palette-closed")
            if self.palette:
                if intent.kind == GestureIntentKind.SCROLL and intent.direction in (ScrollDirection.UP,ScrollDirection.DOWN):
                    self.index = (self.index+(1 if intent.direction==ScrollDirection.DOWN else -1))%len(PALETTE)
                    return self._result("palette", "palette-selection")
                if intent.kind == GestureIntentKind.LEFT_CLICK:
                    self.palette = False
                    return self._offer(PALETTE[self.index], "gesture")
                return self._result("ignored","palette-use-scroll-and-pinch")
            if intent.kind == GestureIntentKind.MOVE_CURSOR:
                if not all(isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v) and 0<=v<=1 for v in (intent.x,intent.y)):
                    return self._result("rejected","invalid-pointer")
                if now-self.last_move < .05:
                    return self._result("ignored","pointer-rate-limited")
                self.last_move = now
                x = 1-intent.x if self.mirror else intent.x
                y = intent.y
                margin=self.margin
                x=max(0.,min(1.,(x-margin)/(1-2*margin)))
                y=max(0.,min(1.,(y-margin)/(1-2*margin)))
                if hybrid:
                    # Position must be validated and cursor move observed before
                    # arming the target; worker never injects input.
                    return self._offer(DesktopAction("move",(x,y)), "hybrid-point")
                return self._offer(DesktopAction("move",(x,y)), "gesture")
            if hybrid:
                return self._result("ignored","hybrid-point-only")
            if intent.kind == GestureIntentKind.LEFT_CLICK:
                return self._offer(DesktopAction("click"), "gesture")
            if intent.kind == GestureIntentKind.SCROLL:
                if intent.direction not in (ScrollDirection.UP,ScrollDirection.DOWN): return self._result("rejected","invalid-direction")
                d = 1 if intent.direction==ScrollDirection.DOWN else -1
                name = {"scroll":"scroll","navigation":"page","zoom":"zoom","context":"context"}.get(mode,"scroll")
                return self._offer(DesktopAction(name, 2*d if name=="scroll" else (-d if name=="zoom" else d)), "gesture")
            return self._result("ignored","unknown-gesture")

    def pump(self):
        with self.lock:
            self._expire()
            if not self.enabled or self.stopped:
                return None
            if self.pending is None:
                observe=getattr(self.backend,"poll_observation",None)
                if callable(observe):
                    try: result=observe()
                    except Exception:
                        cancel=getattr(self.backend,"cancel_observation",None)
                        if callable(cancel):
                            try: cancel()
                            except Exception: pass
                        return self._result("unverified","readback-error; effect-unknown")
                    if isinstance(result,DesktopResult): return self._result(result.kind,result.message)
                return None
            action,target,at,source = self.pending
            cursor = self.pending_cursor
            self.pending = self.pending_cursor = None
            if self.clock()-at>2:
                return self._result("rejected","stale-desktop-command")
            try:
                if self.clock() < at or (source in ("gesture","hybrid-point","gesture-confirmation") and self.clock()-at>.5):
                    if source=="hybrid-point": self.selected=self.selected_cursor=None
                    return self._result("rejected","stale-gesture-command")
                if target is not None and self.backend.active()!=target:
                    if source=="hybrid-point": self.selected=self.selected_cursor=None
                    return self._result("rejected","foreground-changed")
                if cursor is not None and self.backend.cursor_position() != cursor:
                    return self._result("rejected","hybrid-cursor-moved")
                result = self.backend.execute(action,target)
                if source == "hybrid-point":
                    if result.kind == "succeeded" and self.backend.active() == target:
                        position = getattr(self.backend,"cursor_position",None)
                        self.selected_cursor = position() if position else None
                        # Older test doubles can omit the cursor API; the real
                        # backend must provide a readable coordinate.
                        if position and self.selected_cursor is None:
                            self.selected = None
                            return self._result("rejected","cursor-readback-unavailable")
                        self.selected = (target, self.clock()+4)
                        return self._result("target_selected","cursor-position-verified")
                    self.selected = self.selected_cursor = None
                return self._result(result.kind,result.message)
            except Exception as exc:
                if source=="hybrid-point": self.selected=self.selected_cursor=None
                return self._result("failed", f"desktop-error:{type(exc).__name__}")
