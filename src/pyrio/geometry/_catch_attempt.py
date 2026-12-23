"""Whether a fielder could catch a batted ball, played out from contact.

:func:`~pyrio.geometry.find_catch` compares distances. This moves the fielder:
out of the lockout, along the ground, into whichever action the A press gives
(:func:`dive`, :func:`fielder_jump`, :func:`wall_jump`, :func:`clamber`), and
says yes only when that action catches the ball. It also knows the outfield
wall, which a flight on its own doesn't.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .._characters import Ability
from ._catching import CatchKind, catches_at
from ._fielder_actions import (
    CLAMBER_ABOVE_HEAD,
    WALL_JUMP_FRAMES,
    WALL_JUMP_MAX_RISE,
    WALL_JUMP_RANGE,
    DiveKind,
    clamber,
    dive,
    fielder_jump,
    wall_jump,
)
from ._fielders import FIELDER_LOCKOUT_FRAMES, FIELDER_START_LOCATIONS, fielder_reach
from ._walls import wall_at, wall_crossing

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .._characters import Character
    from .._codes import Position, Stadium
    from ._point import Point

__all__ = ["CatchAttempt", "attempt_catch"]

_ACTION_DELAY = 5  # checkForAndSetFielderWallActionsOrDives: no dives until lockout + 5
_WALL_APPROACH = 4.0  # where a fielder with time to spare starts a wall action from
_CLAMBER_APPROACH = 3.0
_CLAMBER_LOOKAHEAD = 10


@dataclass(frozen=True, slots=True, kw_only=True)
class CatchAttempt:
    """A fielder's best try at a batted ball, from contact."""

    character: Character
    position: Position
    kind: CatchKind | None
    """How the ball is caught, or None if it can't be."""
    frame: int
    """When it's caught, in frames after contact; on a miss, when they're closest."""
    press_frame: int | None
    """When A is pressed; None for a standing catch or a miss."""
    ball: Point
    """Where the ball is on ``frame``."""
    ball_path: tuple[Point, ...]
    """Where the ball is each frame from contact to ``frame``. It leaves the
    flight when Suction or Magical Catch takes hold of it."""
    path: tuple[Point, ...]
    """Where the fielder is each frame from contact, ``y`` being how high their feet are."""
    shortfall: float
    """How much further they'd have had to reach, along the ground or, if
    ``is_overhead``, up. 0 when it's caught, or when only the timing is off."""
    is_overhead: bool
    """Whether a miss was over the fielder's highest reach, wall action included."""

    @property
    def is_caught(self) -> bool:
        return self.kind is not None


def attempt_catch(
    stadium: Stadium,
    trajectory: Sequence[Point],
    character: Character,
    position: Position,
    *,
    is_superstar: bool = False,
    sprint: bool = True,
) -> CatchAttempt:
    """How a human-controlled fielder could catch the ball at ``stadium``, played out.

    ``trajectory`` is the flight, as :attr:`pyrio.sim.HitResult.trajectory`
    gives it. In order of preference: a standing catch, a dive, a jump, a wall
    jump, a clamber. The fielder reads the ball perfectly and runs straight,
    as in :func:`fielder_reach`, so a miss is a ball nobody gets to and a catch
    is one the best player could make. Once the ball gets to the outfield wall
    it's off it or over it, and no longer a catch. Hazards aren't modelled.
    """
    if len(trajectory) < 2:
        raise ValueError("trajectory must have at least 2 points")
    attributes = character.attributes.with_superstar() if is_superstar else character.attributes
    start = FIELDER_START_LOCATIONS[position]
    origin = (start[0], 0.0, start[2])
    lockout = FIELDER_LOCKOUT_FRAMES[position]
    landing = len(trajectory) - 1
    end = _wall_frame(stadium, trajectory)
    reaches = [
        fielder_reach(character, position, n, is_superstar=is_superstar, sprint=sprint)
        for n in range(landing + 1)
    ]
    run = [reach.running for reach in reaches]

    def toward(point: Point, distance: float) -> Point:
        dx, dz = point[0] - origin[0], point[2] - origin[2]
        length = math.hypot(dx, dz)
        t = min(distance / length, 1.0) if length else 0.0
        return (origin[0] + dx * t, 0.0, origin[2] + dz * t)

    def running_path(point: Point, frames: int, stop: float = math.inf) -> list[Point]:
        return [toward(point, min(run[n], stop)) for n in range(frames + 1)]

    def result(
        kind: CatchKind,
        frame: int,
        press: int | None,
        path: Sequence[Point],
        ball_path: Sequence[Point] | None = None,
    ) -> CatchAttempt:
        ball_path = ball_path or trajectory[: frame + 1]
        return CatchAttempt(
            character=character,
            position=position,
            kind=kind,
            frame=frame,
            press_frame=press,
            ball=ball_path[-1],
            ball_path=tuple(ball_path),
            path=tuple(path),
            shortfall=0.0,
            is_overhead=False,
        )

    # What the distances allow, on each frame before the ball reaches the wall.
    dives: list[int] = []
    jumps: list[int] = []
    jump_top = fielder_jump(character).top
    for frame in range(1, end + 1):
        if trajectory[frame][1] > jump_top:
            continue
        for catch in catches_at(
            trajectory, frame, character, position, is_superstar=is_superstar, sprint=sprint
        ):
            if catch.kind is CatchKind.STANDARD:
                return result(
                    CatchKind.STANDARD, frame, None, running_path(trajectory[frame], frame)
                )
            (dives if catch.kind is CatchKind.DIVE else jumps).append(frame)

    for target in dives:
        point = trajectory[target]
        for press in range(max(lockout + _ACTION_DELAY, target - 62), target - 5):
            location = toward(point, run[press])
            speed = run[press] - run[press - 1]
            direction = (point[0] - origin[0], point[2] - origin[2])
            tried = dive(
                trajectory,
                press,
                character,
                location,
                speed=speed,
                direction=direction,
                sprint=max(speed / attributes.jogging_speed, 1.0),
                is_superstar=is_superstar,
            )
            if tried is None or tried.kind is DiveKind.MISS:
                continue
            held = tried.held_from
            if press + (tried.frames if held is None else held) > end:
                continue
            kind = CatchKind.DIVE if tried.kind is DiveKind.CATCH else CatchKind.RUNNING
            path = running_path(point, press) + list(tried.path[1:])
            flight = None
            if held is not None:
                flight = [*trajectory[: press + held], *tried.held_path]
            return result(kind, press + tried.frames, press, path, flight)

    for target in jumps:
        point = trajectory[target]
        for press in range(target - 1, lockout - 1, -1):
            before = toward(point, run[press])
            direction = (point[0] - before[0], point[2] - before[2])
            jump = fielder_jump(character, before, direction)
            if target - press >= len(jump.path):
                break
            if jump.reaches(point, target - press):
                path = running_path(point, press) + list(jump.path[1:])
                return result(CatchKind.JUMP, target, press, path)

    if end < landing:
        wall_ball = trajectory[end]
        out = math.hypot(wall_ball[0] - origin[0], wall_ball[2] - origin[2])
        direction = (wall_ball[0] - origin[0], wall_ball[2] - origin[2])
        first_press = lockout + _ACTION_DELAY
        if Ability.WALL_JUMP in attributes.abilities:
            soonest, latest = WALL_JUMP_FRAMES
            for press in range(max(first_press, end - latest), end - soonest + 2):
                stop = max(out - _WALL_APPROACH, 0.0)
                if out - run[press] > WALL_JUMP_RANGE + 2:
                    continue
                location = toward(wall_ball, min(run[press], stop))
                leap = wall_jump(stadium, trajectory, press, character, location, direction)
                if leap is not None and leap.is_caught:
                    path = running_path(wall_ball, press, stop) + list(leap.path[1:])
                    return result(CatchKind.WALL_JUMP, press + leap.frames, press, path)
        if Ability.CLAMBER in attributes.abilities:
            stop = max(out - _CLAMBER_APPROACH, 0.0)
            for press in range(first_press, end):
                if out - run[press] > _CLAMBER_APPROACH + 2:
                    continue
                location = toward(wall_ball, min(run[press], stop))
                climb = clamber(stadium, character, location, direction)
                if climb is None:
                    continue
                low, high = climb.catch_zone
                # Climb until the ball is in the zone, then hold there for it.
                for n in range(climb.grab_frame, climb.top_frame + 1):
                    x, feet, z = climb.path[n]
                    for frame in range(max(press + n, end - _CLAMBER_LOOKAHEAD), end + 1):
                        point = trajectory[frame]
                        if (
                            math.hypot(point[0], point[2]) < math.hypot(x, z)
                            and feet + low < point[1] < feet + high
                            and math.hypot(point[0] - x, point[2] - z) < climb.catch_radius
                        ):
                            path = running_path(wall_ball, press, stop)
                            path += climb.path[1 : n + 1]
                            path += [climb.path[n]] * (frame - press - n)
                            return result(CatchKind.CLAMBER, frame, press, path)
                break  # a later press only gets there later

    # Nobody gets there: how close they come once the ball is on its way down.
    shortfall, frame, is_overhead = math.inf, end, False
    apex = max(range(end + 1), key=lambda n: trajectory[n][1])
    for n in range(max(apex, 1), end + 1):
        point = trajectory[n]
        if point[1] >= attributes.catch_height:
            continue
        reach = run[n] + attributes.catch_radius
        if n >= landing - 1:
            reach = max(reach, reaches[n].diving)
        distance = math.hypot(point[0] - origin[0], point[2] - origin[2])
        if distance - reach < shortfall:
            shortfall, frame = distance - reach, n
    if shortfall == math.inf:  # still over their head when it gets to the wall
        x, height, z = trajectory[end]
        top = jump_top
        if Ability.WALL_JUMP in attributes.abilities:
            top = attributes.catch_height + WALL_JUMP_MAX_RISE
        elif Ability.CLAMBER in attributes.abilities and (wall := wall_at(stadium, x)):
            top = max(top, wall.height + CLAMBER_ABOVE_HEAD)
        along = math.hypot(x - origin[0], z - origin[2]) - run[end] - attributes.catch_radius
        shortfall = max(height - top, along)
        is_overhead = height - top >= along
    return CatchAttempt(
        character=character,
        position=position,
        kind=None,
        frame=frame,
        press_frame=None,
        ball=trajectory[frame],
        ball_path=tuple(trajectory[: frame + 1]),
        path=tuple(running_path(trajectory[frame], frame)),
        shortfall=max(shortfall, 0.0),
        is_overhead=is_overhead,
    )


def _wall_frame(stadium: Stadium, trajectory: Sequence[Point]) -> int:
    """The last frame before the ball reaches the outfield wall, or its landing."""
    crossing = wall_crossing(stadium, trajectory)
    if crossing is None:
        return len(trajectory) - 1
    depth = math.hypot(crossing[0], crossing[2])
    for n, point in enumerate(trajectory):
        if math.hypot(point[0], point[2]) >= depth:
            return max(n - 1, 0)
    return len(trajectory) - 1
