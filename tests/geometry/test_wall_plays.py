"""Who had a play at the wall, and how much room they had."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from pyrio import Character, FielderAction, FielderBobble, Position, Stadium, read_game
from pyrio.geometry import (
    CatchKind,
    Point,
    WallMiss,
    WallPlay,
    attempt_catch,
    wall_at,
    wall_play,
    wall_plays,
)
from pyrio.sim import HitInputs, simulate_hit

FIXTURES = Path(__file__).parent.parent / "fixtures"
PARK = Stadium.MARIO_STADIUM
CENTER = Position.CENTER_FIELD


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


def _play(height: float = 6.5, character: Character = Character.MARIO, **how: float) -> WallPlay:
    return wall_play(PARK, _over_centre(height), character, CENTER, **how)  # type: ignore[arg-type]


def test_every_recorded_wall_jump_catch_was_possible():
    seen = 0
    for path in [*FIXTURES.glob("decoded.2*.json"), *FIXTURES.glob("stat_files/**/*.json")]:
        game = read_game(path)
        for event in game.events:
            fielding = event.fielding
            if (
                fielding is None
                or fielding.action is not FielderAction.WALL_JUMP
                or fielding.bobble is not FielderBobble.NONE
                or fielding.position is None
            ):
                continue
            hit = simulate_hit(HitInputs.from_event(event, stadium=game.stadium))
            play = wall_play(
                game.stadium,
                hit.trajectory,
                fielding.spot.character,
                fielding.position,
                is_superstar=fielding.spot.is_superstar,
            )
            assert play.is_possible, (path.name, event.number)
            seen += 1
    assert seen > 0


def test_a_curving_ball_is_judged_by_the_wall_it_is_heading_for():
    # Hit to centre, bending toward left, where the wall is nearer than it is in centre.
    frames = 260
    ball = tuple((-45.0 * (n / frames) ** 2, 7.0, 100.0 * n / frames) for n in range(frames + 1))
    play = wall_play(PARK, ball, Character.MARIO, Position.LEFT_FIELD)
    assert play.is_possible


def test_a_play_gives_every_frame_that_works():
    ball = _over_centre(6.5)
    play = _play()
    assert play.kind is CatchKind.WALL_JUMP
    assert play.is_possible
    assert play.miss is None
    assert play.press_frames == tuple(range(play.press_frames[0], play.press_frames[-1] + 1))
    assert play.spare_frames > 0
    attempt = attempt_catch(PARK, ball, Character.MARIO, CENTER)
    assert attempt.press_frame in play.press_frames


def test_a_ball_with_less_time_is_harder():
    slow = wall_play(PARK, _over_centre(6.5, 280), Character.MARIO, CENTER)
    fast = wall_play(PARK, _over_centre(6.5, 220), Character.MARIO, CENTER)
    assert slow.difficulty is not None
    assert fast.difficulty is not None
    assert slow.spare_frames > fast.spare_frames
    assert 0.0 < slow.difficulty < fast.difficulty < 1.0


def test_a_slower_player_has_less_room_on_the_same_ball():
    perfect, late, jogging = _play(), _play(reaction_frames=20), _play(sprint_share=0.0)
    assert late.spare_frames == perfect.spare_frames - 20
    assert jogging.spare_frames < perfect.spare_frames
    assert perfect.difficulty == late.difficulty == jogging.difficulty
    never = _play(reaction_frames=250)
    assert never.miss is WallMiss.TOO_FAR
    assert never.miss_by > 0.0


@pytest.mark.parametrize(
    ("character", "height", "miss"),
    [
        (Character.PEACH, 6.5, WallMiss.NO_ABILITY),
        (Character.MARIO, 12.0, WallMiss.TOO_HIGH),
        (Character.MARIO, 2.0, WallMiss.TOO_LOW),
    ],
)
def test_a_miss_says_why(character: Character, height: float, miss: WallMiss):
    play = _play(height, character)
    assert not play.is_possible
    assert play.miss is miss
    assert play.press_frames == ()
    assert play.difficulty is None


def test_a_ball_that_lands_in_the_park_has_no_wall_play():
    ball = tuple((0.0, 5.0 * math.sin(math.pi * n / 100), 0.4 * n) for n in range(101))
    assert wall_play(PARK, ball, Character.MARIO, CENTER).miss is WallMiss.NOT_AT_WALL


def test_clambers_count():
    play = _play(4.6, Character.DIDDY)
    assert play.kind is CatchKind.CLAMBER
    assert play.is_possible


def test_the_easiest_play_comes_first():
    plays = wall_plays(PARK, _over_centre(6.5))
    assert plays
    assert all(play.is_possible for play in plays)
    ratings = [play.difficulty or 0.0 for play in plays]
    assert ratings == sorted(ratings)
    assert plays[0].position is CENTER


def test_only_the_fielders_given_are_considered():
    ball = _over_centre(6.5)
    fielders = [(Character.MARIO, CENTER), (Character.PEACH, Position.LEFT_FIELD)]
    (play,) = wall_plays(PARK, ball, fielders)
    assert play == wall_play(PARK, ball, Character.MARIO, CENTER)
    (star,) = wall_plays(PARK, ball, fielders, superstars={Character.MARIO})
    assert star.spare_frames >= play.spare_frames


def test_settings_are_checked():
    with pytest.raises(ValueError, match="reaction_frames"):
        _play(reaction_frames=-1)
    with pytest.raises(ValueError, match="sprint_share"):
        _play(sprint_share=1.5)
