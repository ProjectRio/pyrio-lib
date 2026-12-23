"""How a fielder's throw flies, and how long it takes to get there.

A port of the game's throw setup (mssb-dtk ``fielder_ai.c``):
``makeThrowVariables`` sets the throw's speed from the thrower's arm, and
``initializeThrowAngle_Speed_Length`` searches for the angle that brings the
ball to the receiver's glove and counts the frames it takes. ``liveBallHitPhysics``
then flies it (:func:`throw_path`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .._characters import Ability
from .._float32 import f32
from ._fielders import BASE_LOCATIONS
from ._park import physics

if TYPE_CHECKING:
    from .._characters import Character
    from .._codes import Stadium
    from ._point import Point

__all__ = [
    "ThrowFlight",
    "ThrowPath",
    "ThrowRelease",
    "throw_flight",
    "throw_path",
    "throw_release",
    "throw_speed_type",
    "wide_throw_target",
]

# The ball's gravity and air resistance while thrown (lbl_3_data_45FC and
# lbl_3_data_4600, the same as a batted ball's): each frame the speed keeps
# 1 - 40 / 10000 of itself.
_GRAVITY = 0.00274999999
_AIR_RESISTANCE = 40
# initializeThrowAngle_Speed_Length's speed for each throwSpeedType from 0 to
# 6, times the arm's. A normal throw is type 3; a chemistry throw and a flicked
# throw each take it one step faster. Types 7 to 9 set the speed outright: a
# lob (slower still for a short one), a high toss from 0.6 radians up, and a
# flat 0.55; type 10 keeps the arm's.
_SPEED_STEPS = (1.3, 1.2, 1.1, 1.0, 0.9, 0.8, 0.7)
_NORMAL_STEP = 3
_LOB, _TOSS, _FLAT, _ARM = 7, 8, 9, 10
_LOB_SPEEDS = ((10.0, 0.3), (15.0, 0.325))  # (shorter than, speed); else 0.35
_TOSS_SPEED, _TOSS_ANGLE = 0.25, 0.6
_FLAT_SPEED = 0.55
_LASER = 1.29999995  # lbl_3_data_4760[2]
_MAX_FRAMES = 900
_SEARCHES = 12
_MAX_SLOWDOWNS = 5
_SHORT_FRAMES = 600
_FLICK_LIFT = 0.0005  # lbl_3_data_4760[0]: gravity a flick's search leaves out
_STEAL = 1.22000003  # lbl_3_data_4760[1]
# A throw home from around straightaway center that falls this far short is
# aimed a little higher than the search settled on.
_HOME_SHORT = (14.0, 20.0)
_HOME_ANGLES = (952, 1096)  # 4096ths of a turn; 1024 is straightaway center
_HOME_EXTRA_ANGLE = 0.015

# throwWindUpFrames: infield, outfield, for a normal arm and with Quick Throw.
_WINDUP = ((6, 12), (0, 0))
# throwWindupReleaseFrames: the frame of the throwing animation the ball leaves
# the hand on, by character: a normal throw, a long one, a toss.
_RELEASE = (
    (7, 30, 5),
    (7, 32, 5),
    (6, 33, 4),
    (7, 32, 5),
    (6, 35, 8),
    (7, 27, 11),
    (6, 22, 7),
    (7, 32, 11),
    (7, 32, 11),
    (5, 31, 4),
    (7, 29, 6),
    (7, 32, 6),
    (6, 26, 6),
    (5, 31, 6),
    (6, 27, 9),
    (5, 31, 6),
    (5, 32, 4),
    (6, 40, 10),
    (5, 38, 6),
    (7, 27, 11),
    (6, 16, 6),
    (6, 38, 6),
    (6, 38, 6),
    (6, 38, 6),
    (6, 35, 8),
    (6, 35, 8),
    (6, 35, 8),
    (6, 31, 10),
    (6, 32, 6),
    (5, 31, 6),
    (5, 31, 6),
    (5, 31, 6),
    (5, 31, 6),
    (6, 52, 8),
    (6, 52, 8),
    (6, 52, 8),
    (6, 52, 8),
    (6, 27, 9),
    (12, 51, 10),
    (6, 34, 5),
    (7, 40, 8),
    (7, 40, 6),
    (6, 26, 6),
    (6, 16, 6),
    (5, 32, 4),
    (5, 32, 4),
    (5, 32, 4),
    (5, 32, 4),
    (7, 39, 7),
    (7, 39, 7),
    (7, 39, 7),
    (7, 39, 7),
    (6, 31, 10),
    (6, 31, 10),
)
_LONG_THROW, _LONG_OUTFIELD_THROW = 45.0, 35.0
_MID_OUTFIELD = 37.0  # from the mound
_ROLL_VERTICAL_SPEED = 0.08  # lbl_3_data_4604: below this the ball starts rolling
_ROLL_MIN_CONTACTS = 2  # lbl_3_data_4608
_STOPPED = 0.005
_WIDE_ANGLES = (64, 96)  # antiChemistryThrowAngleMin and Max, 4096ths of a turn


@dataclass(frozen=True, slots=True, kw_only=True)
class ThrowFlight:
    """A throw as the game sets it up: its speed and angle, and how long it takes."""

    speed: float
    """How far the ball travels per frame as it leaves the hand."""
    angle: float
    """Radians above level."""
    distance: float
    """Along the ground from release to the target."""
    frames: int | None
    """Frames from release until the ball reaches the target, or ``None`` if the
    game's search found no angle that carries it there in the air (the game
    then counts it as 600)."""


def throw_flight(
    thrower: Character,
    receiver: Character,
    start: Point,
    target: Point,
    *,
    is_superstar: bool = False,
    is_flicked: bool = False,
    is_chemistry: bool = False,
    is_laser: bool = False,
    is_in_hand: bool = False,
    is_steal: bool = False,
    receiver_frames: int = 0,
    speed_type: int = _NORMAL_STEP,
) -> ThrowFlight:
    """The game's throw from ``start`` to ``target``, caught by ``receiver``.

    The speed is the thrower's :attr:`~pyrio.CharacterAttributes.throw_speed`
    (with ``is_superstar``, their starred arm), one step faster (1.1 times) for
    a chemistry throw and one more for a flicked one, where the stick swings to
    the base within six frames of pressing A; with both, 1.2 times. A Laser
    Beam throw home is a further 1.3 times. The game then tries up to twelve
    angles, with air resistance and gravity, for one that arrives below the
    top of the receiver's catch zone and above half of it. If the ball would
    arrive before the receiver can get there in ``receiver_frames``, it slows
    the throw by a tenth and lofts it, up to five times.

    ``start`` is where the ball leaves the hand (its height matters);
    ``target`` is where it's thrown to, along the ground.

    ``is_in_hand`` is for a flick made when the thrower already has the ball,
    rather than buffered while it was on its way to them. The game then
    searches for the angle with a little less gravity than the ball flies with,
    so the throw comes in lower than it was aimed. ``is_steal`` is that same
    flick by a catcher throwing at a base stealer, a further 1.22 times as fast.

    ``speed_type`` is the game's ``throwSpeedType`` before the chemistry and
    flick steps: 3 (the default) for the full-speed throw a play at a base
    gets. The game picks softer ones itself when no runner is in danger: 4 to 6
    are 0.9, 0.8 and 0.7 times the arm, 7 a lob (0.35 a frame, 0.325 under 15
    away, 0.3 under 10), 8 a high toss (0.25 a frame, searched from 0.6
    radians up), 9 a flat 0.55 and 10 the arm's own speed; 0 to 2 are 1.3, 1.2
    and 1.1 times. A chemistry throw is a step faster only from types 1 to 3,
    a flick from any type 1 to 6. A throw to the cutoff man is aimed at a
    receiver the game reads from past the end of its table, with no catch
    height: pass a ``receiver`` whose ``catch_height`` is 0 to match it.

    Checked against the game with Bullpen: every throw of types 2 to 7 it
    made in a sweep of traced plays matched in speed, angle and frames.
    """
    attributes = thrower.attributes.with_superstar() if is_superstar else thrower.attributes
    if is_laser and Ability.LASER_BEAM not in attributes.abilities:
        raise ValueError(f"{thrower} has no Laser Beam")
    if is_in_hand and not is_flicked:
        raise ValueError("is_in_hand is only for a flicked throw")
    if is_steal and not is_in_hand:
        raise ValueError("is_steal is only for a throw flicked with the ball in hand")
    if receiver_frames < 0:
        raise ValueError(f"receiver_frames must be 0 or more, not {receiver_frames}")

    if not 0 <= speed_type <= _ARM:
        raise ValueError(f"speed_type must be 0 to {_ARM}, not {speed_type}")

    distance = f32(
        math.sqrt(f32(f32((target[0] - start[0]) ** 2) + f32((target[2] - start[2]) ** 2)))
    )
    # makeThrowVariables, then initializeThrowAngle_Speed_Length
    step = speed_type
    if is_chemistry and 0 < step <= _NORMAL_STEP:
        step -= 1
    if is_flicked and 0 < step <= len(_SPEED_STEPS) - 1:
        step -= 1
    speed = attributes.throw_speed
    angle = 0.0
    if step < len(_SPEED_STEPS):
        if step != _NORMAL_STEP:
            speed = f32(speed * f32(_SPEED_STEPS[step]))
    elif step == _LOB:
        speed = next((f32(v) for under, v in _LOB_SPEEDS if distance < under), f32(0.35))
    elif step == _TOSS:
        speed, angle = f32(_TOSS_SPEED), f32(_TOSS_ANGLE)
    elif step == _FLAT:
        speed = f32(_FLAT_SPEED)
    if is_steal:
        speed = f32(speed * f32(_STEAL))
    if is_laser:
        speed = f32(speed * f32(_LASER))

    air = f32(1.0 - _AIR_RESISTANCE / 10000.0)
    gravity = f32(_GRAVITY)
    receiver_top = f32(receiver.attributes.catch_height - f32(0.2))
    low = 0.2
    if f32(0.2) < f32(0.5 * receiver_top):
        low = f32(0.5 * receiver_top)

    best = angle
    last = 0.0
    delta = 0.025
    past = -9999.9
    arrival = 0
    previous = 0
    slowdowns = 0
    frames = 0
    height = travelled = 0.0
    for search in range(_SEARCHES):
        along = f32(speed * f32(math.cos(angle)))
        rise = f32(speed * f32(math.sin(angle)))
        height = f32(start[1])
        travelled = 0.0
        frames = 0
        while frames < _MAX_FRAMES:
            frames += 1
            along = f32(along * air)
            travelled = f32(travelled + along)
            rise = f32(rise - gravity)
            if is_in_hand:
                rise = f32(rise + f32(_FLICK_LIFT))
            rise = f32(rise * air)
            height = f32(height + rise)
            if travelled > distance:
                arrival = 2 if height < low else 3 if height < receiver_top else 4
                break
            if height < 0.0:
                arrival = 1
                break
        if frames < receiver_frames and slowdowns < _MAX_SLOWDOWNS and arrival != 1:
            slowdowns += 1
            speed = f32(speed * f32(0.9))
            angle = f32(angle + delta)
            continue
        if arrival == 1:  # hit the ground first
            if previous >= 2:
                break
            if f32(travelled - distance) > past:
                best = angle
                past = f32(travelled - distance)
                angle = f32(angle + delta)
            else:
                angle = f32(0.5 * (best + angle))
        elif arrival == 2:  # arrived too low
            if previous <= 1:
                best = angle
                angle = f32(angle + delta)
                delta = f32(delta * f32(0.95))
            elif previous == 4:
                best = angle
                angle = f32(0.5 * (last + angle))
                delta = f32(delta * f32(0.95))
            else:
                if not height > past:
                    break
                best = angle
                angle = f32(angle + delta)
            past = height
        elif arrival == 3:  # in the receiver's glove
            best = angle
            break
        else:  # too high
            if previous <= 2:
                best = angle
                angle = f32(angle - delta) if search == 0 else f32(0.5 * (last + angle))
            else:
                if not height < past:
                    break
                best = angle
                angle = f32(angle - delta)
                delta = f32(delta * f32(0.95))
            past = height
        last = best
        previous = arrival

    if (
        arrival == 1
        and _HOME_SHORT[0] < distance - travelled < _HOME_SHORT[1]
        and (target[0], target[2]) == (BASE_LOCATIONS[0][0], BASE_LOCATIONS[0][2])
        and _HOME_ANGLES[0] < int(2048 * math.atan2(start[2], start[0]) / math.pi) < _HOME_ANGLES[1]
    ):
        best = f32(best + f32(_HOME_EXTRA_ANGLE))

    return ThrowFlight(
        speed=speed,
        angle=best,
        distance=distance,
        frames=None if arrival == 1 else frames,
    )


def _is_past_infield(point: Point) -> bool:
    """Whether a spot is in ``FIELDER_ZONE_MID_OUTFIELD`` or deeper."""
    if abs(point[0]) + point[2] < 40.0:
        return False
    from_mound = math.hypot(point[0], point[2] - 18.4)
    return math.hypot(point[0], point[2]) >= 38.8 and from_mound >= _MID_OUTFIELD


def throw_speed_type(start: Point, target: Point, *, is_runner_going: bool = True) -> int:
    """The ``speed_type`` the game picks for a throw to a base (``fielderAIChooseThrowSpeed``).

    A toss (8) from under 6 away and an easier throw (5) from under 10, else
    full speed (3). With no runner to throw out it's a lob (7) from under 15
    and an easier throw from further, unless the ball is in the outfield. The
    game eases off in a few more cases, by how close the play is.
    """
    distance = math.hypot(target[0] - start[0], target[2] - start[2])
    if distance < 6.0:
        return _TOSS
    if not is_runner_going and not _is_past_infield(start):
        return _LOB if distance < 15.0 else 5
    return 5 if distance < 10.0 else _NORMAL_STEP


@dataclass(frozen=True, slots=True, kw_only=True)
class ThrowRelease:
    """How long a throw takes to leave the hand, once the game has the order."""

    windup: int
    """Frames standing before the throwing animation starts: 6, or 12 from the
    middle of the outfield out. None at all with Quick Throw."""
    animation: int
    """Frames of the animation before the ball is let go."""
    is_long: bool
    """Whether it's the slow long-throw animation: over 45 away, or over 35
    from the outfield."""

    @property
    def frames(self) -> int:
        return self.windup + self.animation


def throw_release(
    thrower: Character, start: Point, target: Point, *, speed_type: int = _NORMAL_STEP
) -> ThrowRelease:
    """How long ``thrower`` takes to let go of a throw from ``start`` to ``target``.

    Counted from the frame the game takes the throw, with the thrower free to
    make it: getting up from a dive, say, comes first. Read from the game's
    tables rather than timed in the game, so take it as good to a frame or two.
    """
    distance = math.hypot(target[0] - start[0], target[2] - start[2])
    outfield = _is_past_infield(start)
    is_long = speed_type < _TOSS and (
        distance > _LONG_THROW or (outfield and distance > _LONG_OUTFIELD_THROW)
    )
    column = 2 if speed_type == _TOSS else 1 if is_long else 0
    quick = Ability.QUICK_THROW in thrower.attributes.abilities
    return ThrowRelease(
        windup=_WINDUP[quick][outfield],
        animation=_RELEASE[thrower.id][column],
        is_long=is_long,
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class ThrowPath:
    """A throw's flight, frame by frame."""

    path: tuple[Point, ...]
    """From the hand to the target, or to where the ball stops short of it."""
    bounces: tuple[int, ...]
    """The frames it hits the ground on, until it rolls."""
    is_there: bool
    """Whether it gets to the target, on the fly or not."""

    @property
    def frames(self) -> int:
        """How many frames it's on its way."""
        return len(self.path) - 1

    @property
    def height(self) -> float:
        """How high the ball is at the end."""
        return self.path[-1][1]


def throw_path(
    stadium: Stadium, flight: ThrowFlight, start: Point, target: Point, *, max_frames: int = 900
) -> ThrowPath:
    """Fly a throw (``liveBallHitPhysics``), bounces and roll included.

    ``flight`` is the throw :func:`throw_flight` set up for the same ``start``.
    ``target`` gives the direction and where to stop, so a throw that goes wide
    is one with another ``target`` (:func:`wide_throw_target`). The ball moves
    first on the frame it's let go. The park only matters once the ball is on
    the ground, and its walls aren't included.
    """
    dx, dz = target[0] - start[0], target[2] - start[2]
    distance = math.hypot(dx, dz)
    if distance == 0.0:
        return ThrowPath(path=(start,), bounces=(), is_there=True)
    dx, dz = dx / distance, dz / distance
    park = physics(stadium)
    ground = park.ground_height
    air = 1.0 - _AIR_RESISTANCE / 10000.0
    along = flight.speed * math.cos(flight.angle)
    rise = flight.speed * math.sin(flight.angle)
    travelled, height = 0.0, start[1]
    path = [start]
    bounces: list[int] = []
    contacts = 0
    rolling = False
    while travelled < distance and len(path) <= max_frames:
        before = travelled, height
        rise = (rise - _GRAVITY) * air
        along *= air
        travelled += along
        height += rise
        if height < ground:
            t = (before[1] - ground) / (before[1] - height)
            travelled = before[0] + t * (travelled - before[0])
            rise *= -(
                park.first_bounce_vertical_keep if contacts == 0 else park.bounce_vertical_keep
            )
            if rise < _ROLL_VERTICAL_SPEED and contacts >= _ROLL_MIN_CONTACTS:
                rolling = True
            if rolling:
                rise = 0.0
            else:
                bounces.append(len(path))
            along *= park.rolling_horizontal_keep if rolling else park.bounce_horizontal_keep
            contacts += 1
            travelled += along * (1.0 - t)
            height = ground + 0.005 + rise * (1.0 - t)
        path.append((start[0] + dx * travelled, height, start[2] + dz * travelled))
        if rolling and along < _STOPPED:
            break
    return ThrowPath(path=tuple(path), bounces=tuple(bounces), is_there=travelled >= distance)


def wide_throw_target(start: Point, target: Point, offset: float) -> Point:
    """Where a bad-chemistry throw goes instead of ``target`` (``makeThrowVariables``).

    A fielder throwing to a base covered by someone they have under 20
    chemistry with throws it wide one time in five, to either side by 64 to 96
    of the game's 4096ths of a turn: 5.6 to 8.4 degrees. ``offset`` picks the
    throw: 0 to 1 for the least to the most, negative for the other side.
    """
    if not -1.0 <= offset <= 1.0:
        raise ValueError(f"offset must be -1 to 1, not {offset}")
    least, most = _WIDE_ANGLES
    turn = math.copysign(least + (most - least) * abs(offset), offset) * math.pi / 2048
    dx, dz = target[0] - start[0], target[2] - start[2]
    return (
        start[0] + dx * math.cos(turn) - dz * math.sin(turn),
        target[1],
        start[2] + dx * math.sin(turn) + dz * math.cos(turn),
    )
