"""Opt-in local voice session; no device or background startup at import."""
from .text_command_parser import EgyptianTextCommandParser

def _phrase(text):
    if not isinstance(text,str) or len(text)>64:
        return None
    return EgyptianTextCommandParser._normalize(text)

def is_wake(text, name="هيفو"):
    return split_wake_command(text, name) == ""

def split_wake_command(text, name="هيفو"):
    """Bare exact name or vocative; command tails require the full vocative."""
    phrase = _phrase(text)
    name = _phrase(name)
    if not name or phrase is None:
        return None
    prefix = "يا " + name
    if phrase in (name, prefix, "يا" + name):
        return ""
    # Vosk may spell the default foreign name as a common Arabic variant.
    # Aliases wake only; they never authorize a command tail.
    if name == "هيفو" and phrase in {"يا هيفوا", "يا هيفوه", "يا هيفا", "ياهيفو", "ياهيفوا"}:
        return ""
    if phrase.startswith(prefix + " "):
        return phrase[len(prefix)+1:]
    return None

def is_sleep(text, name="هيفو"):
    phrase = _phrase(text)
    name = _phrase(name)
    if phrase is None or not name:
        return False
    commands = {"نام يا " + name, "نام", "ارجع للاستعداد", "وضع الاستعداد"}
    return phrase in commands or (phrase.startswith("يا " + name + " ") and phrase[len(name)+4:] in commands)

def would_wake(text, name="هيفو"):
    """Standby policy only; not recognition accuracy or command success."""
    command = split_wake_command(text, name)
    return command is not None and not is_sleep(command, name)

class VoiceSession:
    """UI-thread-only state machine. Standby accepts the wake phrase alone."""
    def __init__(self, idle_seconds=30.0):
        self.state="off"
        self.idle_seconds=idle_seconds
        self.deadline=0.0
        self.continuous=False
    def enable(self):
        self.state="standby"
        self.deadline=0.0
        self.continuous=False
    def disable(self):
        self.state="off"
        self.deadline=0.0
        self.continuous=False
    def activate(self, now, *, continuous=False):
        self.state="active"
        self.continuous=bool(continuous)
        self.renew(now)
    def renew(self, now):
        self.deadline=float("inf") if self.continuous else now+self.idle_seconds
    def sleep(self):
        self.enable()
    def consume(self, role, outcome, now):
        if role!=self.state:
            return None
        if outcome is None or outcome.startswith("audio:failed:") or outcome=="audio:cleanup-failed" or outcome.endswith(":unsupported-sample-rate"):
            self.disable()
            return "fault"
        if role=="standby" and outcome in (
            "audio:routed:session-wake",
            "audio:routed:session-wake-command",
            "audio:routed:session-wake-clarify",
        ):
            self.activate(now)
            if outcome.endswith("session-wake-clarify"):
                return "wake-clarify"
            return "wake-command" if outcome.endswith("session-wake-command") else "wake"
        if role=="active":
            if outcome in ("audio:routed:session-sleep", "audio:routed:session-expired") or now>=self.deadline:
                self.sleep()
                return "sleep"
            if outcome.startswith("audio:routed:") and not outcome.endswith((":rejected",":cancelled",":busy")):
                self.renew(now)
                if outcome == "audio:routed:session-repeat-wake":
                    return "repeat-wake"
        return None
