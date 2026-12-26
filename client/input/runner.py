"""One device worker executes immutable commands in order, with interruptible delays."""

from dataclasses import dataclass, replace
from time import perf_counter_ns

from shared.actions.capabilities import InputCapabilities
from shared.actions.commands import Command, Keys, Pointer, Scroll, Text, Timeline
from shared.actions.holds import transitions
from shared.actions.keys import ALL_MODIFIERS, guard_shortcut
from shared.events import Action, MotionReceipt, Receipt

from .contract import (Binding, Device, FrameExpired, InputOptions, Interrupted, Refusal, Refused,
                       TargetChanged, Uncertain)
from .geometry import RelativeMotion
from .reasons import hold_reason, refusal_reason


# Bound the irrevocable portion of a single accelerated paste.
PASTE_LIMIT = 2048
REPEAT_MS = 12
GAME_MS = 25


@dataclass(frozen=True, slots=True)
class Job:
    action: Action
    binding: Binding
    steps: tuple[Command, ...]
    ticket: int
    expires_ns: int | None = None


def receipt(action, status, reason="", total=None, confirmed=0, uncertain=0, *,
            members=(), fault=None, late_ns=0):
    fields = (action.basis.frame.scope, action.action_id, action.generation, status,
              perf_counter_ns(), reason, total, confirmed if total is not None else None,
              uncertain if total is not None else None)
    if members or late_ns:
        return MotionReceipt(*fields, members=members, fault=fault, late_ns=late_ns)
    return Receipt(*fields)


@dataclass(frozen=True, slots=True)
class Press:
    """One accepted physical down. A timer may release only its own press."""
    started_ns: int
    frame_seq: int
    action_id: str
    owner: tuple | None = None


class Runner:
    def __init__(self, device: Device, options: InputOptions, wait, changed, *,
                 clock=perf_counter_ns, observations=None):
        self.device = device
        self.observations = observations
        self.options = options
        self.policy = InputCapabilities.resolve(options, timeline=options.timeline)
        self.wait = wait
        self.changed = changed
        self.pressed = {}
        self.released = {}
        self._clear_focus = None
        self._continuation = None
        self.last_type = None
        self.typed_ns = None
        self.focus = None
        self.blocked = False
        self.broken = False
        self.stuck = set()
        self.clock = clock
        self.job = None
        self.drag_ns = None
        self.relative = RelativeMotion()
        self.motion_note = ""
        self._batch_keys = getattr(device, "press_chord", None)
        self._paste = getattr(device, "paste", None) if options.type_paste else None
        self._cleanup_up = getattr(device, "cleanup_up", None)
        bind = getattr(device, "bind_submit", None)
        if bind is not None:
            bind(self._authorize)

    def report_refusal(self, job, operation, error: Refused):
        if self.observations is not None:
            self.observations.refusal(job.action, operation, error)

    def _authorize(self):
        if self.job is None:
            raise Interrupted
        self.wait(self.job, 0)

    def _returned(self):
        # A revoke racing an already-entered OS call cannot recall its effect.
        try:
            self._authorize()
        except Interrupted:
            raise Uncertain from None

    def _delay_until(self, start_ns, minimum_ms):
        elapsed = (self.clock() - start_ns) / 1e6
        self.wait(self.job, max(0, minimum_ms - elapsed))

    def _normal_up(self, key, *, click=False):
        if key not in self.pressed:
            raise Refused(Refusal.NOT_OWNED)
        # Only normal releases observe the minimum. Cleanup must never wait.
        minimum = self.options.tap_ms
        if click and isinstance(key, int) and self.options.game_mode:
            minimum = max(minimum, GAME_MS)
        self._delay_until(self.pressed[key].started_ns, minimum)
        if isinstance(key, int) and not click:
            if self.drag_ns is not None and self.drag_ns > self.pressed[key].started_ns:
                self._delay_until(self.drag_ns, 16)
            else:
                # Keep the existing cross-call release minimum.
                self._delay_until(self.pressed[key].started_ns, 36)
        self._authorize()
        self._up(key)
        if self.options.game_mode and isinstance(key, str):
            self.released[key] = self.clock()

    def release_through(self, frame_seq):
        self.release([key for key, p in self.pressed.items() if p.frame_seq <= frame_seq])

    def release(self, keys=None):
        """Only release known successful presses, including during revoke and disconnect."""
        self.relative.reset()
        if keys is None:
            keys = tuple(self.pressed)
            self.last_type = None
        for key in reversed(tuple(keys)):
            if key not in self.pressed or key in self.stuck:
                continue
            try:
                self._up(key, cleanup=True)
            except Exception:
                self.stuck.add(key)
                self.broken = True
        self.changed(self.pressed, self.broken)

    def _up(self, key, *, cleanup=False):
        if key not in self.pressed:
            raise Refused(Refusal.NOT_OWNED)
        try:
            release = self._cleanup_up if cleanup and self._cleanup_up else self.device.up
            release(key)
        except Refused:
            # A definite rejection leaves our key down. Keep it for cleanup.
            raise
        except Exception:
            # Do not send a second release after an ambiguous result.
            self.broken = True
            del self.pressed[key]
            self.changed(self.pressed, True)
            raise
        del self.pressed[key]
        if type(key) is int and not any(type(k) is int for k in self.pressed):
            self.drag_ns = None
        self.changed(self.pressed, self.broken)
        self.progress = True

    def guard(self, kind=None, point=None):
        self.wait(self.job, 0)
        if kind:
            focus = self.device.check(self.job.binding.monitors, kind, point)
            if self._continuation is not None and self._continuation != focus:
                raise TargetChanged
            if self._clear_focus is not None and self._clear_focus != focus:
                raise TargetChanged
            if kind == "type":
                if self.focus is not None and self.focus != focus:
                    raise TargetChanged
                self.focus = focus
            self.wait(self.job, 0)
            return focus

    def _press(self, stamp, owner=None):
        action = self.job.action
        return Press(stamp, action.basis.frame.seq, action.action_id, owner)

    def owners(self):
        """Transient tokens for scheduling. Never persist speculative transitions."""
        return {f"button{k}" if type(k) is int else k: press.owner
                for k, press in self.pressed.items()}

    def _down(self, key, owner=None):
        self.guard("key" if isinstance(key, str) else "button")
        if key in self.pressed:
            raise Refused(Refusal.ALREADY_OWNED)
        try:
            self.device.down(key)
        except (Refused, Interrupted):
            raise
        except Exception:
            # No proof of a successful press. Never issue an unowned release.
            self.broken = True
            self.changed(self.pressed, True)
            raise
        self.pressed[key] = self._press(self.clock(), owner)
        self.changed(self.pressed, self.broken)
        self.progress = True

    def _keys(self, name, chord):
        if name == "keyup":
            key, = chord
            self._normal_up(key)
            return
        try:
            guard_shortcut(self.pressed, set(chord))
        except ValueError:
            raise Refused(Refusal.SHORTCUT_CONFLICT) from None
        if self.options.game_mode and chord[-1] in self.released:
            self._delay_until(self.released[chord[-1]], GAME_MS)
        batch = self._batch_keys
        if batch is not None and len(chord) > 1:
            self.guard("key")
            batch(chord)
            stamp = self.clock()
            self.pressed.update(dict.fromkeys(chord, self._press(stamp)))
            self.changed(self.pressed, self.broken)
            self.progress = True
        else:
            for key in chord:
                self._down(key)
        if name == "key":
            for key in reversed(chord):
                self._normal_up(key)

    def _type(self, step: Text):
        text = step.text
        delay = 2 if step.delay_ms is None else step.delay_ms
        self.guard("type")
        if delay and self.typed_ns is not None:
            self._delay_until(self.typed_ns, delay)
        start = 0
        eligible = (step.allow_paste and self._paste is not None and not self.pressed
                    and (delay <= 2 or self.job.action.phase == "begin"))
        while eligible and len(text) - start >= self.options.paste_threshold:
            self.guard("type")
            end = min(start + PASTE_LIMIT, len(text))
            if text[end-1:end+1] == "\r\n":
                end -= 1
            pasted = self._paste(text[start:end], lambda: self.guard("type"))
            if pasted is False:
                break  # This suffix was definitely not attempted. Do not replay its prefix.
            if pasted is not True:
                raise Uncertain
            self.typed_ns = self.clock()
            self.progress = True
            start = end
        for i, char in enumerate(text[start:], start):
            if i and delay:
                self.wait(self.job, delay)
            self.guard("type")
            self.device.text(char)
            self.typed_ns = self.clock()
            self.progress = True
        if delay and step.delay_ms is not None and start < len(text):
            self._returned()
            self._delay_until(self.typed_ns, delay)

    def _move(self, target):
        buttons = [press.started_ns for key, press in self.pressed.items() if type(key) is int]
        if not buttons:
            self.guard("move", target)
            self.device.move(*target)
            self.progress = True
            return

        self._delay_until(max(buttons), 20)
        self.guard("button")
        origin = self.device.cursor()
        for point in self.job.binding.drag(origin, target):
            if self.drag_ns is not None:
                self._delay_until(self.drag_ns, 1000 / 120)
            self.guard("move", point)
            self.device.move(*point)
            self.progress = True
            self.drag_ns = self.clock()

    def _button(self, step: Pointer):
        button = step.button
        if step.name != "mouseup":
            self._down(button)
        if step.name != "mousedown":
            self._normal_up(button, click=step.name == "click")

    def _perform(self, step: Text | Pointer | Scroll | Keys):
        if isinstance(step, Text):
            self._type(step)
            return
        if isinstance(step, Pointer) and step.point is not None:
            self._move(step.point)
            if step.button is None:
                return
        total = step.repeat * (len(step.chords) if isinstance(step, Keys) else 1)
        for i in range(total):
            if isinstance(step, Scroll):
                self.guard("scroll")
                self.device.scroll(step.direction)
                self.progress = True
            elif isinstance(step, Pointer):
                self._button(step)
            else:
                self._keys(step.name, step.chords[i % len(step.chords)])
            if step.delay_ms:
                self._returned()
                self.wait(self.job, step.delay_ms)
            elif step.delay_ms is None and step.name in ("key", "click") and i + 1 < total:
                self.wait(self.job, REPEAT_MS)

    def timed_text(self, job, operation, focus):
        """A text segment is a regular input job with the preceding focus constraint."""
        self.last_type = None
        self.focus = focus
        return self.run(replace(job, steps=(operation,)), continuation=focus is not None)

    def timed(self, job, step, focus):
        """Use the same focus, authorization, ownership and cleanup as ordinary input."""
        return self._with_job(job, self._timed, step, focus)

    def _timed(self, job, step, focus):
        self.last_type = None
        self._continuation = focus
        self.guard()
        if step.verb in ("down", "up"):
            token, = step.args
            key = int(token[-1]) if token.startswith("button") else token
            if step.verb == "down":
                self._down(key, step.owner)
            else:
                self._normal_up(key, click=step.owner is not None)
        elif step.verb == "scroll":
            self._perform(Scroll("scroll", step.args[0]))
        elif step.verb == "relative":
            self.guard("button")
            self.motion_note = ""
            native = getattr(self.device, "move_relative", None)
            if self.options.game_mode and native and native(*step.args):
                self.relative.reset()
            else:
                self.motion_note = self.relative.move(
                    job.binding, self.device.cursor(), step.args, self._move_checked)
        elif step.verb == "move":
            self.relative.reset()
            point = step.args
            if not job.binding.contains(point):
                raise Refused(Refusal.POINT_SCOPE)
            if step.owner is None:
                self._move(point)
            else:
                # Timed trajectories were already interpolated and checked at admission.
                self.guard("move", point)
                self.device.move(*point)
                self.drag_ns = self.clock()
        elif step.verb not in ("delay", "release"):
            raise Refused
        self._returned()
        return self.clock()

    def _move_checked(self, point):
        if not self.job.binding.contains(point):
            raise Refused(Refusal.POINT_SCOPE)
        self._move(point)

    def _execute(self, step):
        self.relative.reset()
        name = step.name
        self.guard()
        if name != "type":
            self.last_type = None
        elif self.last_type == self.job.action.action_id:
            if self.blocked:
                raise Interrupted
        else:
            self.last_type = self.job.action.action_id
            self.typed_ns = None
            self.focus = None
            self.blocked = False
        clear = isinstance(step, (Keys, Text)) and step.clearmodifiers
        restore = [k for k in self.pressed if k in ALL_MODIFIERS] if clear else []
        if not restore:
            self._perform(step)
            return

        # Bind removal, input and restoration to the same focus and local grant.
        self._clear_focus = self.guard("key")
        kept = self.pressed.keys() - set(restore)
        try:
            for key in reversed(restore):
                self._normal_up(key)
            try:
                self._perform(step)
            except Refused:
                # A definite refusal permits restoration, never replay of the input.
                # Do not combine a modifier with a partially submitted tap.
                if self.pressed.keys() == kept:
                    for key in restore:
                        self._down(key)
                raise
            for key in restore:
                self._down(key)
        finally:
            self._clear_focus = None

    def abandon(self, result, program):
        """Undo only our own presses and skipped releases, never unrelated held keys."""
        self.release([key for key, p in self.pressed.items() if p.action_id == result.action_id])
        return self.reconcile(result, skipped=program)

    def reconcile(self, result, *, skipped=(), clear_all=False):
        """Clean up skipped releases. Never assume a held edge after an uncertain write."""
        releases = {step.edge for step in skipped if step.name in ("keyup", "mouseup")}
        edges = {step.edge for step in skipped if step.edge is not None}
        for step in skipped:
            if not isinstance(step, Timeline):
                continue
            for motion in step.motions:
                if motion.kind in ("down", "up"):
                    edges.add(motion.control)
                if motion.kind == "up":
                    releases.add(motion.control)
        if clear_all and self.pressed:
            self.release()
        elif releases:
            self.release([k for k in self.pressed if k in releases])
        result = replace(result, ended_ns=perf_counter_ns())
        if self.broken:
            return replace(result, status="unknown", reason="input state unknown, authorization ended",
                           holds_cleared=False, all_holds_released=False)
        if clear_all:
            return replace(result, all_holds_released=True)
        if edges:
            return replace(result, holds_cleared=edges.isdisjoint(self.pressed))
        return result

    def _with_job(self, job, execute, *args):
        """The native submit hook has authority only while the runner is executing this job."""
        self.job = job
        try:
            return execute(job, *args)
        finally:
            self.job = None

    def run(self, job, *, continuation=False):
        return self._with_job(job, self._run, continuation)

    def _run(self, job, continuation):
        self._continuation = self.focus if continuation else None
        count = len(job.steps)
        try:
            transitions(job.steps, self.pressed, self.policy)
        except ValueError as error:
            return receipt(job.action, "not_sent", hold_reason(error), count)

        before = set(self.pressed)
        confirmed = uncertain = 0
        clear_all = False
        status, reason = "completed", ""
        for step in job.steps:
            self.progress = False
            try:
                self._execute(step)
                self._returned()
            except TargetChanged:
                status, reason = "cancelled", "input target changed"
            except FrameExpired:
                status, reason = "cancelled", "video gap"
            except Interrupted:
                status, reason = "cancelled", "input stopped"
            except Refused as error:
                self.report_refusal(job, step.name, error)
                status, reason = "failed", refusal_reason(error)
            except Exception:
                status, reason = "unknown", "device result unknown"
                if getattr(self.device, "cleanup_failed", False):
                    self.broken = True
            else:
                confirmed += 1
                if step.name == "type":
                    self._continuation = self.focus
                elif step.name not in ("keyup", "mouseup"):
                    self._continuation = None
                continue
            if step.name == "type":
                self.blocked = True
            elif step.name in ("keyup", "mouseup"):
                before.discard(step.edge)
            if status == "unknown" or self.progress:
                uncertain += 1
            if isinstance(step, Pointer) and step.point is not None and any(type(k) is int for k in self.pressed):
                # Never continue the compound with a failed cross-turn drag still held.
                before = {k for k in before if type(k) is not int}
            # A later click may depend on this move even across a semicolon.
            # Release only assistant-owned holds whose scheduled up was skipped.
            for pending in job.steps[confirmed + 1:]:
                if pending.name in ("keyup", "mouseup"):
                    before.discard(pending.edge)
            if isinstance(step, (Keys, Text)) and step.clearmodifiers:
                # A prior-turn modifier is not one of this command's explicit edges.
                clear_all = bool((before & (ALL_MODIFIERS)) - self.pressed.keys())
            break

        if confirmed != count:
            # A failed composite must not leak a newly pressed button or modifier.
            self.release([k for k in self.pressed if k not in before])
            if confirmed or (uncertain and status != "unknown"):
                status = "partial"
        if self.broken:
            status, reason = "unknown", "input state unknown, authorization ended"
        result = receipt(job.action, status, reason, count, confirmed, uncertain)
        if confirmed != count and not self.broken:
            # Account only for this group's explicit edges. This never asserts
            # that any unrelated key, including a user-held one, is up.
            edges = {s.edge for s in job.steps if s.edge is not None}
            if edges and edges.isdisjoint(self.pressed):
                result = replace(result, holds_cleared=True)
        return self.reconcile(result, clear_all=True) if clear_all else result
