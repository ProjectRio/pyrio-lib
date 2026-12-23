"""Catches played out from contact, wall included."""

from __future__ import annotations

import math
from itertools import pairwise
from pathlib import Path

import pytest

from pyrio import AtBatResult, Character, Position, Stadium, read_game
from pyrio.geometry import (
    FIELDER_LOCKOUT_FRAMES,
    FIELDER_START_LOCATIONS,
    CatchKind,
    Point,
    attempt_catch,
    wall_at,
)
from pyrio.sim import HitInputs, simulate_hit

STAT_FILES = Path(__file__).parent.parent / "fixtures" / "stat_files"
PARK = Stadium.MARIO_STADIUM


def _wall_z() -> float:
    wall = wall_at(PARK, 0.0)
    assert wall is not None
    return wall.z_at(0.0)


def _over_centre(height: float, frames: int = 280) -> tuple[Point, ...]:
    """A ball to dead centre, ``height`` up a unit short of the wall and landing past it."""
    far = _wall_z() + 8.0
    t = (_wall_z() - 1.0) / far
    apex = height / (4 * t * (1 - t))
    steps = [i / frames for i in range(frames + 1)]
    return tuple((0.0, 4 * apex * s * (1 - s), far * s) for s in steps)


def test_every_recorded_catch_can_be_made():
    seen = 0
    for path in sorted(STAT_FILES.rglob("*.json")):
        game = read_game(path)
        for event in game.events:
            fielding = event.fielding
            if not event.result.is_caught or fielding is None or fielding.position is None:
                continue
            if event.result is AtBatResult.FOUL_CATCH:
                continue
            try:
                hit = simulate_hit(HitInputs.from_event(event, stadium=game.stadium))
            except ValueError:
                continue
            attempt = attempt_catch(
                game.stadium, hit.trajectory, fielding.spot.character, fielding.position
            )
            assert attempt.is_caught, (path.name, event.number)
            seen += 1
    assert seen > 30


def test_the_wall_abilities_rob_a_home_run():
    def kind(character: Character, height: float) -> CatchKind | None:
        ball = _over_centre(height)
        return attempt_catch(PARK, ball, character, Position.CENTER_FIELD).kind

    over_the_wall = 4.6  # the wall is 4 high
    assert kind(Character.MARIO, 6.5) is CatchKind.WALL_JUMP
    assert kind(Character.DK, over_the_wall) in (CatchKind.JUMP, CatchKind.CLAMBER)
    assert kind(Character.DIDDY, over_the_wall) is CatchKind.CLAMBER
    assert kind(Character.PEACH, 6.5) is None
    assert kind(Character.MARIO, 12.0) is None


@pytest.mark.parametrize("height", [1.5, 6.5])
def test_the_path_is_the_fielders_whole_play(height: float):
    ball = _over_centre(height)
    attempt = attempt_catch(PARK, ball, Character.MARIO, Position.CENTER_FIELD)
    assert attempt.is_caught
    assert attempt.shortfall == 0.0
    lockout = FIELDER_LOCKOUT_FRAMES[Position.CENTER_FIELD]
    x, _, z = FIELDER_START_LOCATIONS[Position.CENTER_FIELD]
    assert set(attempt.path[:lockout]) == {(x, 0.0, z)}
    # no step longer than a full sprint, bar the wall jump's own leap
    fastest = 1.4 * Character.MARIO.attributes.jogging_speed
    ground = attempt.path[: (attempt.press_frame or attempt.frame) + 1]
    steps = [math.dist(a, b) for a, b in pairwise(ground)]
    assert max(steps) <= fastest + 1e-6


def test_a_ball_off_the_wall_is_not_a_catch():
    # It would come down where the fielder can stand, if the wall weren't there.
    ball = _over_centre(3.0)
    attempt = attempt_catch(PARK, ball, Character.PEACH, Position.LEFT_FIELD)
    assert not attempt.is_caught
    assert attempt.shortfall > 0.0
    assert math.hypot(attempt.ball[0], attempt.ball[2]) < _wall_z()


def test_a_miss_says_how_far_and_which_way():
    high = attempt_catch(PARK, _over_centre(15.0), Character.PEACH, Position.CENTER_FIELD)
    assert not high.is_caught
    assert high.is_overhead
    assert 5.0 < high.shortfall < 15.0
    x, _, z = FIELDER_START_LOCATIONS[Position.CENTER_FIELD]
    wide = tuple(((x + 30.0) * n / 60, 1.0, z * n / 60) for n in range(61))
    far = attempt_catch(PARK, wide, Character.PEACH, Position.CENTER_FIELD)
    assert not far.is_caught
    assert not far.is_overhead
    assert far.shortfall > 10.0


def test_a_flight_needs_two_points():
    with pytest.raises(ValueError, match="trajectory"):
        attempt_catch(PARK, ((0.0, 0.0, 0.0),), Character.MARIO, Position.PITCHER)
