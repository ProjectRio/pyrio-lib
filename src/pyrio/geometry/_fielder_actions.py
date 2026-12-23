"""What a fielder does after the A press: jumps, dives, wall jumps and clambers.

:func:`~pyrio.geometry.find_catch` asks whether a ball could be caught from
contact. These functions start later, at the press, from wherever the fielder
is by then, and give the path the game moves them along. From mssb-dtk
``fielder.c``: ``startFielderJump`` and ``jumpSetPosAndVelo``, ``divingCatch``
and ``calculateMinDiveDistAndEndingCoords``, ``wallJumpInitialization`` and
``fielderMovement_VelocityDuringCatchAnimations``, ``clamberInitialization``,
``setClamberPos``, ``clamberJumpOffWall`` and ``clamberCheckCatch``;
``mag_BirdoSlidingCatchSetCoordinates`` for Suction and Magical Catch; and
``setFielderVelocity_someSituation`` for running with the ball. The constants
are ``jumpArray``, ``slidingCatchArray``, ``slidingCatchMultipliers``,
``fielderActionConstants`` and ``specialFielderActionConstants``
(``gameplay_tables.c``).

One press can become any of them. Near a wall a human's fielder with Wall Jump
or Clamber tries that first, then a dive, and a press that is none of these is
a jump.

Paths have one point per frame: ``path[0]`` is where the fielder is at the
press and ``path[n]`` where they are after ``n`` frames, ``y`` being how high
their feet are.

Tongue Catch is a dive like any other, only drawn differently: what it's worth
is Yoshi's long ``dive_range``. Suction and Magical Catch have the reach of the
same dive but bring the ball to the fielder, who doesn't move.

Not modelled: other fielders and hazards in the way, and terrain no ball can be
caught on.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

from .._characters import Ability
from .._float32 import f32
from ._catching import (
    FAST_BALL_SPEED,
    FLY_BALL_APEX,
    JUMP_DRIFT,
    jump_catch_distance,
    jump_heights,
)
from ._mesh import FOUL_BIT, Surface
from ._raycast import park_triangles, to_mesh

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from .._characters import Character, CharacterAttributes
    from .._codes import Stadium
    from ._point import Point

__all__ = [
    "WALL_JUMP_FRAMES",
    "WALL_JUMP_RANGE",
    "Clamber",
    "Dive",
    "DiveKind",
    "DiveReach",
    "FielderJump",
    "WallJump",
    "carry_path",
    "clamber",
    "dive",
    "dive_reach",
    "fielder_jump",
    "wall_jump",
]

_RIGHT_ANGLE_UNITS = 1024  # the game's angles: 4096 to a turn

# slidingCatchArray and slidingCatchMultipliers, without and with Sliding
# Catch: most frames before the catch a dive can start, fewest, frames a dive
# that catches nothing lasts at least; and how much the run-up counts for, how
# far past the catch range a dive is still made and missed.
_DIVE_FRAMES = ((45, 6, 25), (60, 6, 25))
_DIVE_RUN = (1.0, 1.2)

# Suction and Magical Catch (specialFielderActionConstants): how many frames
# before the ball would get there they take hold of it, in a dive and in a
# running catch, and how long Magical Catch then takes to bring it in.
_HOLD_DIVE_FRAMES = 10
_HOLD_RUNNING_FRAMES = 5
_MAGICAL_FRAMES = 45
# Where Magical Catch brings the ball, along the ground and up
# (FielderHitboxConsts._08 and infieldDiveHeight, the same for every Magikoopa;
# airOrFastRadius for a running catch, whose height is read off the animation).
_MAGICAL_DIVE_HAND = (0.8, 0.3)
_MAGICAL_RUNNING_HAND = 1.2

# ballDashEffect_1_5: moveFielder applies it to the speed twice over.
_BALL_DASH = 1.5 * 1.5
_HOLDER_DELAY = 6  # ballHolderMoveDelayFrames
_ACCELERATION_FRAMES = 15
_DIVE_MISS_MARGIN = 5.0
_RUNNING_CATCH_MAX_FRAME = 30  # diveMaxFrame
_RUNNING_CATCH_MIN_FRAME = 6  # diveMinFrame
_RUNNING_CATCH_MIN_SPEED = 0.07
_TURN_KEEPS_SPEED = 0x2A8  # turn further than this to dive and the run-up starts from nothing
_DIVE_FACING = 0x100  # a low ball must be this close to the fielder's angle from home
_DIVE_BEHIND = 15.0  # and no further past the fielder than this

WALL_JUMP_RANGE = 7.0
"""How far from the wall, or from where the ball meets it, a wall jump can start."""
WALL_JUMP_FRAMES = (25, 50)
"""A ball can be caught by a wall jump started this many frames before it
reaches the wall: at least the first, fewer than the second."""
_WALL_JUMP_FRAMES_TO_WALL = 15
_WALL_JUMP_CONTACT_HEIGHT = 2.5
_WALL_JUMP_MIN_RISE = 2.5
WALL_JUMP_MAX_RISE = 6.5
_WALL_JUMP_MISS_PUSH = 2.5
_WALL_JUMP_MISS_RISE = 2.5
_WALL_JUMP_FACING = 0x300
_WALL_MARGIN = 1.0
_WALL_JUMP_LEAN = 0.8
_WALL_FALL_GRAVITY = 0.007
_WALL_FALL_SPEED = 0.15
_WALL_FALL_KEEP = 0.95
_WALL_JUMP_LAND_FRAMES = 20
_NO_WALL = 999.9

_CLAMBER_RANGE = 5.0
_CLAMBER_RUN_SPEED = 0.15
_CLAMBER_RISE = 0.15
_CLAMBER_GRAVITY = 0.007
_CLAMBER_WALL_GAP = 0.5
_CLAMBER_CLIMB_SPEED = 0.1
CLAMBER_ABOVE_HEAD = 1.0  # clamberCheckCatch: the catch zone runs this far over catch_height
_CLAMBER_HOP = (0.2, 0.1)  # off the wall, up
_CLAMBER_HOP_KEEP = 0.95
_CLAMBER_HOP_GRAVITY = 0.02


def _attributes(character: Character, is_superstar: bool) -> CharacterAttributes:
    return character.attributes.with_superstar() if is_superstar else character.attributes


def _angle(x: float, z: float) -> int:
    """``calculateAngleFromCoordinates``: truncated, in 4096ths of a turn."""
    if x == 0.0:
        return _RIGHT_ANGLE_UNITS if z >= 0.0 else 3 * _RIGHT_ANGLE_UNITS
    angle = int(math.atan2(z, x) * (2 * _RIGHT_ANGLE_UNITS) / math.pi)
    return angle + 4 * _RIGHT_ANGLE_UNITS if angle < 0 else angle


def _angle_between(a: int, b: int) -> int:
    difference = abs(a - b)
    return min(difference, 4 * _RIGHT_ANGLE_UNITS - difference)


def _unit(direction: tuple[float, float] | None) -> tuple[float, float] | None:
    """The direction at length 1, or None for a fielder standing still."""
    if direction is None:
        return None
    length = math.hypot(*direction)
    return None if length == 0.0 else (direction[0] / length, direction[1] / length)


# --- jump ----------------------------------------------------------------------


@dataclass(frozen=True, slots=True, kw_only=True)
class FielderJump:
    """A jump, from the press to the landing."""

    character: Character
    path: tuple[Point, ...]
    apex: float
    """How high the fielder's feet get: 2.1, or 3.8 with Super Jump."""
    catch_radius: float
    """How far along the ground from the fielder the ball can be."""
    catch_height: float
    """How far above the fielder's feet the ball can be."""

    @property
    def top(self) -> float:
        """The highest ball the jump can catch."""
        return self.apex + self.catch_height

    def reaches(self, point: Point, frame: int) -> bool:
        """Whether a ball at ``point`` is in the catch zone ``frame`` frames after the press."""
        x, feet, z = self.path[frame]
        return (
            math.hypot(point[0] - x, point[2] - z) <= self.catch_radius
            and feet <= point[1] <= feet + self.catch_height
        )


def fielder_jump(
    character: Character,
    location: Point = (0.0, 0.0, 0.0),
    direction: tuple[float, float] | None = None,
) -> FielderJump:
    """The jump a fielder at ``location`` makes, moving in ``direction`` (x, z) or standing.

    The direction is fixed at the press: the stick does nothing in the air.
    Only which way they were moving counts, not how fast, as a jump always
    travels 0.075 a frame.
    """
    attributes = character.attributes
    heights = jump_heights(Ability.SUPER_JUMP in attributes.abilities)
    dx, dz = _unit(direction) or (0.0, 0.0)
    x, _, z = location
    path = [(x, 0.0, z)]
    path += [
        (x + dx * JUMP_DRIFT * n, height, z + dz * JUMP_DRIFT * n)
        for n, height in enumerate(heights, start=1)
    ]
    return FielderJump(
        character=character,
        path=tuple(path),
        apex=max(heights),
        catch_radius=jump_catch_distance(attributes),
        catch_height=attributes.catch_height,
    )


# --- dive ----------------------------------------------------------------------


class DiveKind(Enum):
    """What an A press meant as a dive turns into."""

    CATCH = "catch"
    """A diving catch."""
    RUNNING = "running"
    """A catch on the run: the ball was close enough not to need the dive."""
    MISS = "miss"
    """A dive that can't catch the ball."""


@dataclass(frozen=True, slots=True, kw_only=True)
class DiveReach:
    """How far from the fielder a ball can come down for each kind of dive.

    Distances are along the ground from the fielder at the press.
    """

    character: Character
    frames: int
    """The frame after the press the ball is caught on."""
    running: float
    """Nearer than this the fielder gets there running, without a dive."""
    diving: float
    """The furthest ball a dive catches."""
    missing: float
    """Between ``diving`` and this the fielder dives and misses."""
    window: tuple[int, int]
    """The fewest and most frames before the catch the press can come."""

    @property
    def is_possible(self) -> bool:
        """Whether a dive can start this many frames before the catch."""
        return self.window[0] <= self.frames <= self.window[1]


def _dive_run(attributes: CharacterAttributes, frames: int, speed: float) -> float:
    """``calculateMinDiveDistAndEndingCoords``: the run-up a dive of ``frames`` counts on.

    The game takes a full 15-frame run up to jogging speed off the end even
    when the dive is shorter, so a very short dive from standing counts on
    less than nothing. Kept as it is.
    """
    jogging = f32(attributes.jogging_speed)
    acceleration = f32(jogging / _ACCELERATION_FRAMES)
    speed = f32(speed)
    total = 0.0
    used = 0
    for _ in range(_ACCELERATION_FRAMES + 1):
        speed = f32(speed + acceleration)
        if speed > jogging:
            total = f32(total + jogging)
            break
        total = f32(total + speed)
        used += 1
    return f32(total + f32(jogging * (frames - used - 1)))


def _reach(
    character: Character,
    frames: int,
    speed: float,
    sprint: float,
    is_superstar: bool,
    sliding_catch: bool | None,
) -> DiveReach:
    attributes = _attributes(character, is_superstar)
    sliding = Ability.SLIDING_CATCH in attributes.abilities
    if sliding_catch is not None:
        sliding = sliding_catch
    run = f32(_dive_run(attributes, frames, speed) * f32(sprint))
    longest, shortest, _ = _DIVE_FRAMES[sliding]
    return DiveReach(
        character=character,
        frames=frames,
        running=run,
        diving=f32(f32(run * f32(_DIVE_RUN[sliding])) + attributes.dive_range),
        missing=f32(run + attributes.dive_range + _DIVE_MISS_MARGIN),
        window=(shortest, longest),
    )


def dive_reach(
    character: Character,
    frames: int,
    *,
    speed: float = 0.0,
    sprint: float = 1.0,
    is_superstar: bool = False,
    sliding_catch: bool | None = None,
) -> DiveReach:
    """How far a fielder can dive for a ball they'd catch ``frames`` frames after the press.

    ``speed`` is how fast they're already moving toward the ball, and
    ``sprint`` the sprint multiplier, 1 to 1.4. ``frames`` is measured to the
    catch: a fly ball is caught the frame before it lands, so it can be pressed
    for 46 frames before the landing at most, 61 with Sliding Catch.
    ``sliding_catch`` overrides whether the character has the ability, to show
    what it's worth.

    The reach is given for any ``frames``; ``is_possible`` says whether the
    game starts a dive then.
    """
    if frames < 1:
        raise ValueError(f"frames must be 1 or more, not {frames}")
    return _reach(character, frames, speed, sprint, is_superstar, sliding_catch)


@dataclass(frozen=True, slots=True, kw_only=True)
class Dive:
    """A dive, or the running catch the game makes instead."""

    character: Character
    kind: DiveKind
    frames: int
    """Frames from the press to the catch, or to the end of a dive that misses."""
    path: tuple[Point, ...]
    """The fielder's body, which stops short of the ball by the dive's range. With
    Suction or Magical Catch it stays where it was."""
    ball: Point | None
    """Where the ball is caught; None on a miss."""
    held_from: int | None = None
    """With Suction or Magical Catch, how many frames after the press the ball
    stops and starts coming to the fielder. None for any other catch."""
    held_path: tuple[Point, ...] = ()
    """The ball on each frame from ``held_from`` to the catch. Suction's end (the
    mouth) and a Magical running catch's (the hand) are read off the animation
    in the game, so here their height is a guess."""


def _slide(start: Point, end: tuple[float, float], frames: int) -> tuple[Point, ...]:
    """A straight run at an even speed, as the game moves a fielder through a catch."""
    return tuple(
        (
            start[0] + (end[0] - start[0]) * n / frames,
            0.0,
            start[2] + (end[1] - start[2]) * n / frames,
        )
        for n in range(frames + 1)
    )


def dive(
    trajectory: Sequence[Point],
    frame: int,
    character: Character,
    location: Point,
    *,
    speed: float = 0.0,
    direction: tuple[float, float] | None = None,
    sprint: float = 1.0,
    is_superstar: bool = False,
) -> Dive | None:
    """What pressing A for a dive does, or None when it isn't one (so it's a jump).

    ``trajectory`` is the ball's flight, one point per frame from contact to
    landing, ``frame`` the frame of the press, and ``location`` the fielder
    then, moving at ``speed`` in ``direction`` (x, z) with ``sprint`` the
    sprint multiplier (over 1 means sprinting).

    A fly ball (apex 5 or more) is dived for where it lands. A lower one is
    searched for the first frame it's low enough and in reach, and only if
    it's within 22.5 degrees of the fielder as seen from home plate.

    Close enough to run to, the catch is a running one. Just out of range, the
    fielder dives and misses. Further than that they don't dive at all, unless
    they're sprinting: a sprinting fielder's press is always at least a dive.

    With Suction, in a dive, or Magical Catch the fielder stays put, though the
    reach counts the running they'd have done. The ball stops 10 frames before
    it would have been caught (5 for a running catch) and comes to them: in
    those 10 frames, or in 45 for a Magical Catch dive.
    """
    landing = len(trajectory) - 1
    if not 0 <= frame <= landing:
        raise ValueError(f"frame must be 0 to {landing}, not {frame}")
    attributes = _attributes(character, is_superstar)
    sliding = Ability.SLIDING_CATCH in attributes.abilities
    longest, shortest, miss_frames = _DIVE_FRAMES[sliding]
    heading = _unit(direction)
    x, _, z = location

    def ball(n: int) -> Point:
        """The ball ``n`` frames after the press; it stays where it lands."""
        return trajectory[min(frame + n, landing)]

    def reach_at(n: int) -> tuple[float, DiveReach]:
        point = ball(n)
        dx, dz = point[0] - x, point[2] - z
        toward = speed
        if heading is not None and (
            _angle_between(_angle(dx, dz), _angle(*heading)) > _TURN_KEEPS_SPEED
        ):
            toward = 0.0
        return math.hypot(dx, dz), _reach(character, n, toward, sprint, is_superstar, None)

    def body_to(point: Point, short_by: float, frames: int) -> tuple[Point, ...]:
        dx, dz = point[0] - x, point[2] - z
        distance = math.hypot(dx, dz)
        t = max((distance - short_by) / distance, 0.05) if distance else 0.0
        return _slide(location, (x + dx * t, z + dz * t), frames)

    suction = Ability.SUCTION in attributes.abilities
    magical = Ability.MAGICAL_CATCH in attributes.abilities

    def brought(kind: DiveKind, n: int, hand: float, height: float, lead: int, last: int) -> Dive:
        """The ball stopped ``lead`` frames out and brought in over ``last``."""
        held = max(n - lead, 0)
        point = ball(held)
        toward = _unit((ball(n)[0] - x, ball(n)[2] - z)) or (0.0, 0.0)
        end = (x + toward[0] * hand, height, z + toward[1] * hand)
        path = tuple(
            (
                point[0] + (end[0] - point[0]) * k / last,
                point[1] + (end[1] - point[1]) * k / last,
                point[2] + (end[2] - point[2]) * k / last,
            )
            for k in range(last + 1)
        )
        return Dive(
            character=character,
            kind=kind,
            frames=held + last,
            path=((x, 0.0, z),) * (held + last + 1),
            ball=end,
            held_from=held,
            held_path=path,
        )

    def caught(n: int) -> Dive:
        if magical:
            hand, height = _MAGICAL_DIVE_HAND
            return brought(DiveKind.CATCH, n, hand, height, _HOLD_DIVE_FRAMES, _MAGICAL_FRAMES)
        if suction:
            mouth = attributes.catch_height / 2
            lead = min(n, _HOLD_DIVE_FRAMES)
            return brought(DiveKind.CATCH, n, 0.0, mouth, lead, lead)
        return Dive(
            character=character,
            kind=DiveKind.CATCH,
            frames=n,
            path=body_to(ball(n), attributes.dive_range, n),
            ball=ball(n),
        )

    def running(n: int) -> Dive:
        if magical:
            hand, height = _MAGICAL_RUNNING_HAND, attributes.catch_height / 2
            lead = min(n, _HOLD_RUNNING_FRAMES)
            return brought(DiveKind.RUNNING, n, hand, height, lead, lead)
        # diveStartOffset, by weight: how far short of the ball the body stops
        offset = (0.3, 0.5, 0.6, 0.7, 0.8)[attributes.weight]
        return Dive(
            character=character,
            kind=DiveKind.RUNNING,
            frames=n,
            path=body_to(ball(n), offset, n),
            ball=ball(n),
        )

    def missed(n: int) -> Dive | None:
        if n > 0:
            n = max(n, miss_frames)
            point = ball(n)
            toward = _unit((point[0] - x, point[2] - z))
        else:
            n = miss_frames
            toward = heading
        if toward is None:
            return None
        if suction or magical:
            return Dive(
                character=character,
                kind=DiveKind.MISS,
                frames=n,
                path=((x, 0.0, z),) * (n + 1),
                ball=None,
            )
        still_moving = heading is not None and (
            _angle_between(_angle(*toward), _angle(*heading)) <= _TURN_KEEPS_SPEED
        )
        run = _dive_run(attributes, n, speed if still_moving else 0.0)
        end = (x + toward[0] * run, z + toward[1] * run)
        return Dive(
            character=character,
            kind=DiveKind.MISS,
            frames=n,
            path=_slide(location, end, n),
            ball=None,
        )

    def no_dive(n: int = -1) -> Dive | None:
        return missed(n) if sprint > 1.0 else None

    if max(point[1] for point in trajectory) >= FLY_BALL_APEX:
        if landing - frame > longest:
            return no_dive()
        n = landing - frame - 1
        if n < shortest:
            return no_dive(n)
        # The distance is to the landing spot, the run-up to the frame before it.
        distance = math.hypot(trajectory[-1][0] - x, trajectory[-1][2] - z)
        reach = reach_at(n)[1]
        if distance <= reach.running:
            if n > _RUNNING_CATCH_MAX_FRAME or distance / n < _RUNNING_CATCH_MIN_SPEED:
                return no_dive(n)
            return running(n)
        if distance < reach.diving:
            return caught(n)
        if distance < reach.missing and ball(0)[1] >= FLY_BALL_APEX:
            return missed(n)
        return no_dive(n)

    now = ball(0)
    from_home = math.hypot(x, z)
    if _angle_between(
        _angle(now[0], now[2]), _angle(x, z)
    ) > _DIVE_FACING or from_home + _DIVE_BEHIND < math.hypot(now[0], now[2]):
        return no_dive()

    def running_before(n: int) -> Dive | None:
        """The latest frame up to ``n`` a running catch can be made on."""
        if n > _RUNNING_CATCH_MAX_FRAME:
            return None
        for m in range(n, _RUNNING_CATCH_MIN_FRAME, -2):
            if ball(m)[1] > attributes.catch_height:
                continue
            if reach_at(m)[0] / m >= _RUNNING_CATCH_MIN_SPEED:
                return running(m)
        return None

    after = ball(1)
    if math.hypot(after[0] - now[0], after[2] - now[2]) > FAST_BALL_SPEED:
        first = max(_closest_frame(ball, x, z, longest + 15), 3)
        near_miss = -1
        for n in range(first, min(first + 30, longest + 1), 2):
            point = ball(n)
            if point[1] > attributes.line_drive_catch_height:
                continue
            if (
                from_home + 5.0 < math.hypot(point[0], point[2])
                and math.hypot(now[0] - x, now[2] - z) < 3.0
            ):
                break
            distance, reach = reach_at(n)
            if distance <= reach.running:
                return running_before(n)
            if distance < reach.diving:
                return caught(n)
            if distance < reach.missing and near_miss < 0:
                near_miss = n
        return missed(near_miss) if near_miss > 0 else no_dive()

    for n in range(shortest, longest, 2):
        if ball(n)[1] > attributes.catch_height:
            continue
        distance, reach = reach_at(n)
        if distance <= reach.running:
            return running_before(n)
        if distance < reach.diving:
            return caught(n)
    return no_dive()


def _closest_frame(ball: Callable[[int], Point], x: float, z: float, most: int) -> int:
    """``futureFrameForClosestBall``: every other frame, until the ball stops getting closer."""
    best = math.inf
    closest = 0
    for n in range(0, most, 2):
        point = ball(n)
        distance = (point[0] - x) ** 2 + (point[2] - z) ** 2
        if distance >= best:
            break
        best, closest = distance, n
    return closest


# --- walls ---------------------------------------------------------------------


def _cast(
    stadium: Stadium, start: Point, end: Point
) -> tuple[Point, tuple[float, float], Surface] | None:
    """What a level line from ``start`` to ``end`` hits: the point, its (x, z) normal, the surface.

    The park only: hazards, which move, aren't in it.
    """
    hit = park_triangles(stadium).ray_cast(to_mesh(start), to_mesh(end))
    if hit is None:
        return None
    _, point, normal, tag = hit
    length = math.hypot(normal[0], normal[2]) or 1.0
    return (
        (point[0], -point[1], point[2]),
        (normal[0] / length, normal[2] / length),
        Surface(tag & ~FOUL_BIT),
    )


def _climbable(
    stadium: Stadium, start: tuple[float, float], end: tuple[float, float], height: float
) -> tuple[Point, tuple[float, float]] | None:
    hit = _cast(stadium, (start[0], height, start[1]), (end[0], height, end[1]))
    return (hit[0], hit[1]) if hit is not None and hit[2] is Surface.WALL else None


@dataclass(frozen=True, slots=True, kw_only=True)
class WallJump:
    """A wall jump, from the press to the end of the landing."""

    character: Character
    is_caught: bool
    """Whether it catches the ball. False when the ball is over it, or the
    fielder jumped at the wall and not at the ball."""
    frames: int
    """Frames from the press to the top, where the ball is caught."""
    path: tuple[Point, ...]
    contact: Point
    """Where the fielder plants on the wall, 15 frames in."""
    apex: Point
    """The fielder's feet at the top."""
    ball: Point | None
    """Where the ball is caught; None on a miss."""


def wall_jump(
    stadium: Stadium,
    trajectory: Sequence[Point],
    frame: int,
    character: Character,
    location: Point,
    direction: tuple[float, float],
) -> WallJump | None:
    """The wall jump pressing A starts, or None when it doesn't start one.

    ``trajectory`` is the ball's flight, one point per frame from contact,
    ``frame`` the frame of the press, and ``location`` the fielder then,
    moving in ``direction`` (x, z): a fielder standing still can't wall jump.

    The fielder needs Wall Jump, and a wall within ``WALL_JUMP_RANGE``. To
    catch the ball they must be that close to where it meets the wall, heading
    within 67.5 degrees of there, and press 25 to 49 frames before it arrives.
    The ball must be more than 2.5 over their standing catch height, and no
    more than 6.5 over it. They reach the wall 2.5 up after 15 frames, whatever
    the distance, then rise evenly to the ball.
    """
    if not 0 <= frame < len(trajectory):
        raise ValueError(f"frame must be 0 to {len(trajectory) - 1}, not {frame}")
    attributes = character.attributes
    heading = _unit(direction)
    if Ability.WALL_JUMP not in attributes.abilities or heading is None:
        return None
    height = attributes.catch_height
    x, _, z = location

    def ball(n: int) -> Point:
        return trajectory[min(frame + n, len(trajectory) - 1)]

    def deep(n: int) -> float:
        point = ball(n)
        return math.hypot(point[0], point[2])

    # The first frame the ball is within a unit of the wall, 25 to 50 out.
    limit = _wall_distance(stadium, trajectory, frame) - _WALL_MARGIN
    first, last = WALL_JUMP_FRAMES
    index = next((n for n in range(first - 1, last) if deep(n) > limit), last)
    if index < first or ball(index)[1] < _WALL_JUMP_MIN_RISE + height:
        return None

    meets = ball(index)
    dx, dz = meets[0] - x, meets[2] - z
    distance = math.hypot(dx, dz)
    if (
        index < last
        and 0.0 < distance <= WALL_JUMP_RANGE
        and _angle_between(_angle(dx, dz), _angle(*heading)) <= _WALL_JUMP_FACING
    ):
        reach = WALL_JUMP_RANGE / distance
        if not _climbable(
            stadium, (x, z), (x + dx * reach, z + dz * reach), _WALL_JUMP_CONTACT_HEIGHT
        ):
            return None
        # Up to five frames sooner than that, while the ball is still low enough
        # to reach. (A loop before this one, meant to back off 0.8 from the
        # wall, stops before it starts.)
        top = index
        for k in range(5):
            if top < first:
                break
            if k and ball(top)[1] > height + WALL_JUMP_MAX_RISE:
                top += 1
                break
            top -= 1
        caught_at = ball(top)
        lean = _WALL_JUMP_LEAN / deep(top)
        is_caught = caught_at[1] <= height + WALL_JUMP_MAX_RISE
        apex = (
            caught_at[0] * (1 + lean),
            caught_at[1] - height if is_caught else WALL_JUMP_MAX_RISE,
            caught_at[2] * (1 + lean),
        )
        contact = (meets[0], _WALL_JUMP_CONTACT_HEIGHT, meets[2])
    else:
        # Not at the ball: straight ahead into the wall, and off it.
        hit = _climbable(
            stadium,
            (x, z),
            (x + heading[0] * WALL_JUMP_RANGE, z + heading[1] * WALL_JUMP_RANGE),
            _WALL_JUMP_CONTACT_HEIGHT,
        )
        if hit is None:
            return None
        point, normal = hit
        top, is_caught, caught_at = index, False, None
        contact = (point[0], _WALL_JUMP_CONTACT_HEIGHT, point[2])
        apex = (
            point[0] + normal[0] * _WALL_JUMP_MISS_PUSH,
            _WALL_JUMP_CONTACT_HEIGHT + _WALL_JUMP_MISS_RISE,
            point[2] + normal[1] * _WALL_JUMP_MISS_PUSH,
        )

    path = _straight((x, 0.0, z), contact, _WALL_JUMP_FRAMES_TO_WALL)
    path += _straight(contact, apex, max(top - _WALL_JUMP_FRAMES_TO_WALL, 1))[1:]
    path += _fall_from_wall(apex)
    return WallJump(
        character=character,
        is_caught=is_caught,
        frames=top,
        path=tuple(path),
        contact=contact,
        apex=apex,
        ball=caught_at if is_caught else None,
    )


def _wall_distance(stadium: Stadium, trajectory: Sequence[Point], frame: int) -> float:
    """``estimateWhereBallWillHitWall``: how far from home the wall is, the way the ball is going.

    The game works it out again every frame, along a straight line from where
    the ball is, so what a curving ball will do later isn't in it.
    """
    if len(trajectory) < 2:
        return _NO_WALL
    now = max(frame, 1)
    (x, _, z), before = trajectory[now], trajectory[now - 1]
    way = _unit((x - before[0], z - before[2]))
    if way is None:
        return _NO_WALL
    hit = _cast(stadium, (x, 0.5, z), (x + 200.0 * way[0], 0.5, z + 200.0 * way[1]))
    if hit is None or hit[2] not in (Surface.WALL, Surface.UNCLIMBABLE_WALL):
        return _NO_WALL
    return math.hypot(hit[0][0], hit[0][2])


def _straight(start: Point, end: Point, frames: int) -> list[Point]:
    return [
        (
            start[0] + (end[0] - start[0]) * n / frames,
            start[1] + (end[1] - start[1]) * n / frames,
            start[2] + (end[2] - start[2]) * n / frames,
        )
        for n in range(frames + 1)
    ]


def _fall_from_wall(apex: Point) -> list[Point]:
    """Down from a wall jump, drifting toward home plate, and the landing."""
    x, y, z = apex
    from_home = math.hypot(x, z)
    vx, vz = -_WALL_FALL_SPEED * x / from_home, -_WALL_FALL_SPEED * z / from_home
    falling = 0.0
    out: list[Point] = []
    while y > 0.0:
        vx *= _WALL_FALL_KEEP
        vz *= _WALL_FALL_KEEP
        x += vx
        z += vz
        falling -= _WALL_FALL_GRAVITY
        y = max(y + falling, 0.0)
        out.append((x, y, z))
    return out + [(x, 0.0, z)] * _WALL_JUMP_LAND_FRAMES


@dataclass(frozen=True, slots=True, kw_only=True)
class Clamber:
    """A climb straight up the wall, and the hop back off it."""

    character: Character
    path: tuple[Point, ...]
    grab_frame: int
    """When the fielder is on the wall and can climb."""
    top_frame: int
    """When they can climb no higher."""
    top: float
    """How high their feet get: the wall's height less their own."""
    normal: tuple[float, float]
    """Which way the wall faces (x, z)."""
    catch_radius: float
    """How far along the ground from the fielder the ball can be."""
    catch_zone: tuple[float, float]
    """The lowest and highest ball they can catch, above their feet."""

    @property
    def highest_catch(self) -> float:
        """The highest ball they can catch."""
        return self.top + self.catch_zone[1]


def clamber(
    stadium: Stadium,
    character: Character,
    location: Point,
    direction: tuple[float, float],
) -> Clamber | None:
    """The climb pressing A starts, holding up all the way, or None when it doesn't start one.

    The fielder needs Clamber and a wall within 5 in the ``direction`` they're
    moving. The game gives the run to the wall 34 frames however near it is.
    Then they climb 0.1 a frame for as long as there is wall in front of their
    ``catch_height``, so everyone's head gets to the top of the wall, and the
    catch zone runs 1.0 over that. A second press hops off, as here at the top.
    On the wall, left and right would move them along it.
    """
    attributes = character.attributes
    heading = _unit(direction)
    if Ability.CLAMBER not in attributes.abilities or heading is None:
        return None
    x, _, z = location
    hit = _climbable(
        stadium,
        (x, z),
        (x + heading[0] * _CLAMBER_RANGE, z + heading[1] * _CLAMBER_RANGE),
        _CLAMBER_WALL_GAP,
    )
    if hit is None:
        return None
    point, normal = hit
    wall_x = point[0] + normal[0] * _CLAMBER_WALL_GAP
    wall_z = point[2] + normal[1] * _CLAMBER_WALL_GAP

    grab_frame = int(f32(f32(_CLAMBER_RANGE) / f32(_CLAMBER_RUN_SPEED))) + 1
    path: list[Point] = [(x, 0.0, z)]
    rise, feet = _CLAMBER_RISE, 0.0
    for n in range(1, grab_frame + 1):
        rise -= _CLAMBER_GRAVITY
        feet = max(feet + rise, 0.0)
        path.append((x + (wall_x - x) * n / grab_frame, feet, z + (wall_z - z) * n / grab_frame))

    behind = (wall_x + 5.0 * normal[0], wall_z + 5.0 * normal[1])
    beyond = (wall_x - 5.0 * normal[0], wall_z - 5.0 * normal[1])
    while _climbable(
        stadium, behind, beyond, feet + _CLAMBER_CLIMB_SPEED + attributes.catch_height
    ):
        feet += _CLAMBER_CLIMB_SPEED
        path.append((wall_x, feet, wall_z))
    top_frame, top = len(path) - 1, feet

    out, up = _CLAMBER_HOP
    x, z = wall_x, wall_z
    while True:
        x += normal[0] * out
        z += normal[1] * out
        feet = max(feet + up, 0.0)
        path.append((x, feet, z))
        if feet <= 0.0:
            break
        out *= _CLAMBER_HOP_KEEP
        up -= _CLAMBER_HOP_GRAVITY

    return Clamber(
        character=character,
        path=tuple(path),
        grab_frame=grab_frame,
        top_frame=top_frame,
        top=top,
        normal=normal,
        catch_radius=attributes.catch_radius,
        # hitbox[5], two thirds of the centred catch radius, up to a unit over their head
        catch_zone=(
            attributes.centred_catch_radius * 2 / 3,
            attributes.catch_height + CLAMBER_ABOVE_HEAD,
        ),
    )


# --- running with the ball -----------------------------------------------------


def carry_path(
    character: Character, start: Point, target: Point, *, is_superstar: bool = False
) -> tuple[Point, ...]:
    """The fielder on each frame of running the ball from ``start`` to ``target``.

    A fielder with the ball stands still for the first 6 frames the stick is
    held, then speeds up to jogging speed over 15, and can't sprint. Ball Dash
    makes that 2.25 times as fast: the game multiplies by 1.5 once in
    ``setFielderVelocity_someSituation`` and again in the code that calls it.
    """
    attributes = _attributes(character, is_superstar)
    jogging = attributes.jogging_speed
    dash = _BALL_DASH if Ability.BALL_DASH in attributes.abilities else 1.0
    dx, dz = target[0] - start[0], target[2] - start[2]
    distance = math.hypot(dx, dz)
    path = [start] * (_HOLDER_DELAY + 1)
    covered = speed = 0.0
    while covered < distance:
        speed = min(speed + jogging / _ACCELERATION_FRAMES, jogging) * dash
        covered = min(covered + speed, distance)
        t = covered / distance
        path.append((start[0] + dx * t, start[1], start[2] + dz * t))
    return tuple(path)
