"""Which fielders had a play at the outfield wall, and how much room they had to make it.

:func:`~pyrio.geometry.attempt_catch` gives the best a perfect fielder could do.
This measures how far from perfect they could have been: every frame the A press
works on, and how late they could have set off.
"""

from __future__ import annotations

import enum
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .._characters import Ability, Character
from .._codes import Position
from ._catch_attempt import (
    _ACTION_DELAY,  # pyright: ignore[reportPrivateUsage]
    _CLAMBER_APPROACH,  # pyright: ignore[reportPrivateUsage]
    _CLAMBER_LOOKAHEAD,  # pyright: ignore[reportPrivateUsage]
    _WALL_APPROACH,  # pyright: ignore[reportPrivateUsage]
    _wall_frame,  # pyright: ignore[reportPrivateUsage]
)
from ._catching import CatchKind
from ._fielder_actions import WALL_JUMP_FRAMES, WALL_JUMP_MAX_RISE, clamber, wall_jump
from ._fielders import FIELDER_LOCKOUT_FRAMES, FIELDER_START_LOCATIONS, fielder_reach

if TYPE_CHECKING:
    from collections.abc import Container, Iterable, Sequence

    from .._codes import Stadium
    from ._point import Point

__all__ = ["WallMiss", "WallPlay", "wall_play", "wall_plays"]

_OUTFIELD = (Position.LEFT_FIELD, Position.CENTER_FIELD, Position.RIGHT_FIELD)
_SEARCHES = 24  # halvings: far finer than a frame's run

# How often people make the play: a logistic fit to the 805 fair balls in 1,326
# games that only a wall jump could catch, 356 of them caught. Neither count
# helps past its cap.
_CHANCE = -5.192
_CHANCE_PER_SPARE = 0.0841
_CHANCE_PER_PRESS = 0.0980
_SPARE_CAP = 45
_PRESS_CAP = 24


class WallMiss(enum.Enum):
    """Why a fielder had no play at the wall."""

    NO_ABILITY = "no wall ability"
    NOT_AT_WALL = "never reaches the wall"
    TOO_HIGH = "too high"
    TOO_LOW = "too low"
    TOO_FAR = "too far"


@dataclass(frozen=True, slots=True, kw_only=True)
class WallPlay:
    """One fielder's chance of a wall jump or a clamber on a batted ball."""

    character: Character
    position: Position
    kind: CatchKind | None
    """``WALL_JUMP`` or ``CLAMBER``, whichever they can do; None without either ability."""
    press_frames: tuple[int, ...]
    """Every frame after contact that pressing A makes the catch, for a fielder who
    set off at once and ran straight there. Empty when they had no play."""
    spare_frames: int
    """How many frames late they could have set off and still had one frame to press A."""
    difficulty: float | None
    """How often human players fail to make a play like it, from 0 to 1; None
    when there was no play. Fitted on wall jumps, from the time to spare and the
    length of the press window; clambers are too rare to have been checked alone.
    It rates the ball, so ``reaction_frames`` and ``sprint_share`` don't change it."""
    miss: WallMiss | None
    """Why they had no play, or None when they had one."""
    miss_by: float
    """How far off a miss was: the height of the ball, or the run that was missing."""

    @property
    def is_possible(self) -> bool:
        return bool(self.press_frames)


def wall_play(
    stadium: Stadium,
    trajectory: Sequence[Point],
    character: Character,
    position: Position,
    *,
    is_superstar: bool = False,
    reaction_frames: int = 0,
    sprint_share: float = 1.0,
) -> WallPlay:
    """The wall jump or clamber a human-controlled fielder had on a batted ball.

    ``trajectory`` is the flight, as :attr:`pyrio.sim.HitResult.trajectory` gives
    it. The fielder starts from their usual spot, sets off when the lockout ends,
    and runs straight at where the ball meets the wall, mashing sprint. For a less
    than perfect player, ``reaction_frames`` has them set off that much later, and
    ``sprint_share`` gives them that share of what sprinting adds, from 0 to 1.
    Whether they had an easier catch isn't considered: see :func:`attempt_catch`.
    """
    if reaction_frames < 0:
        raise ValueError(f"reaction_frames must be 0 or more, not {reaction_frames}")
    if not 0.0 <= sprint_share <= 1.0:
        raise ValueError(f"sprint_share must be 0 to 1, not {sprint_share}")
    abilities = character.attributes.abilities
    if Ability.WALL_JUMP in abilities:
        kind = CatchKind.WALL_JUMP
    elif Ability.CLAMBER in abilities:
        kind = CatchKind.CLAMBER
    else:
        kind = None

    def missed(miss: WallMiss, by: float = 0.0) -> WallPlay:
        return WallPlay(
            character=character,
            position=position,
            kind=kind,
            press_frames=(),
            spare_frames=0,
            difficulty=None,
            miss=miss,
            miss_by=by,
        )

    if kind is None:
        return missed(WallMiss.NO_ABILITY)
    end = _wall_frame(stadium, trajectory)
    if end >= len(trajectory) - 1:
        return missed(WallMiss.NOT_AT_WALL)

    start = FIELDER_START_LOCATIONS[position]
    ball = trajectory[end]
    direction = (ball[0] - start[0], ball[2] - start[2])
    out = math.hypot(*direction)

    def after(distance: float) -> Point:
        t = distance / out
        return (start[0] + direction[0] * t, 0.0, start[2] + direction[1] * t)

    first = FIELDER_LOCKOUT_FRAMES[position] + _ACTION_DELAY
    if kind is CatchKind.WALL_JUMP:
        there = max(out - _WALL_APPROACH, 0.0)

        def works(press: int, distance: float) -> bool:
            leap = wall_jump(stadium, trajectory, press, character, after(distance), direction)
            return leap is not None and leap.is_caught

        soonest, latest = WALL_JUMP_FRAMES
        presses = [p for p in range(max(first, end - latest), end - soonest + 3) if works(p, there)]
        low, high = 2.5, WALL_JUMP_MAX_RISE
        low, high = (
            low + character.attributes.catch_height,
            high + character.attributes.catch_height,
        )
    else:
        there = max(out - _CLAMBER_APPROACH, 0.0)
        climb = clamber(stadium, character, after(there), direction)
        if climb is None:
            return missed(WallMiss.NOT_AT_WALL)
        low, high = climb.catch_zone[0], climb.highest_catch
        last = -1
        for n in range(climb.grab_frame, climb.top_frame + 1):
            x, feet, z = climb.path[n]
            for frame in range(end - _CLAMBER_LOOKAHEAD, end + 1):
                point = trajectory[frame]
                if (
                    math.hypot(point[0], point[2]) < math.hypot(x, z)
                    and feet + climb.catch_zone[0] < point[1] < feet + climb.catch_zone[1]
                    and math.hypot(point[0] - x, point[2] - z) < climb.catch_radius
                ):
                    last = max(last, frame - n)
        presses = list(range(first, last + 1))

        def works(press: int, distance: float) -> bool:
            return clamber(stadium, character, after(distance), direction) is not None

    if not presses:
        if ball[1] > high:
            return missed(WallMiss.TOO_HIGH, ball[1] - high)
        if ball[1] < low:
            return missed(WallMiss.TOO_LOW, low - ball[1])
        return missed(WallMiss.TOO_HIGH if ball[1] > (low + high) / 2 else WallMiss.TOO_LOW)

    # The nearest they have to get. How close they are is all that matters after that.
    near, far = 0.0, there
    if works(presses[-1], 0.0):
        far = 0.0
    else:
        for _ in range(_SEARCHES):
            middle = (near + far) / 2
            if works(presses[-1], middle):
                far = middle
            else:
                near = middle
    lockout = FIELDER_LOCKOUT_FRAMES[position]

    def running(frames: int, *, sprint: bool = True) -> float:
        reach = fielder_reach(character, position, frames, is_superstar=is_superstar, sprint=sprint)
        return reach.running

    def arrival(run: Sequence[float]) -> int | None:
        return next((n for n, distance in enumerate(run) if distance >= far), None)

    perfect = [running(n) for n in range(presses[-1] + 1)]
    run = perfect
    if reaction_frames or sprint_share < 1.0:
        jog = [running(n, sprint=False) for n in range(len(perfect))]
        paced = [a + sprint_share * (b - a) for a, b in zip(jog, perfect, strict=True)]
        run = ([0.0] * reaction_frames + paced)[: len(perfect)]
    arrives = arrival(run)
    if arrives is None:
        return missed(WallMiss.TOO_FAR, far - run[-1])

    def measure(run: Sequence[float], arrives: int) -> tuple[tuple[int, ...], int]:
        made = tuple(p for p in presses if works(p, min(run[p], there)))
        return made, presses[-1] - max(arrives, lockout)

    made, spare = measure(run, arrives)
    ideal = (made, spare) if run is perfect else measure(perfect, arrival(perfect) or 0)
    return WallPlay(
        character=character,
        position=position,
        kind=kind,
        press_frames=made,
        spare_frames=spare,
        difficulty=_difficulty(len(ideal[0]), ideal[1]),
        miss=None,
        miss_by=0.0,
    )


def _difficulty(presses: int, spare: int) -> float:
    score = (
        _CHANCE
        + _CHANCE_PER_SPARE * min(spare, _SPARE_CAP)
        + _CHANCE_PER_PRESS * min(presses, _PRESS_CAP)
    )
    return 1 / (1 + math.exp(score))


def wall_plays(
    stadium: Stadium,
    trajectory: Sequence[Point],
    fielders: Iterable[tuple[Character, Position]] | None = None,
    *,
    superstars: Container[Character] = (),
    reaction_frames: int = 0,
    sprint_share: float = 1.0,
) -> tuple[WallPlay, ...]:
    """Every wall jump or clamber that could have caught a batted ball, the easiest first.

    ``fielders`` are who to consider: those on the field, say. Without it,
    every character at each outfield position. ``superstars`` are the ones
    playing as superstars; the rest is as for :func:`wall_play`.
    """
    if fielders is None:
        fielders = [(c, p) for p in _OUTFIELD for c in Character]
    plays = [
        wall_play(
            stadium,
            trajectory,
            character,
            position,
            is_superstar=character in superstars,
            reaction_frames=reaction_frames,
            sprint_share=sprint_share,
        )
        for character, position in fielders
    ]
    return tuple(
        sorted(
            (play for play in plays if play.is_possible),
            key=lambda play: (play.difficulty or 0.0, -play.spare_frames),
        )
    )
