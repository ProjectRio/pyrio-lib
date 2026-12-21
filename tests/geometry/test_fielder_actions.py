"""Jumps, dives, wall jumps and clambers, from the game's fielding code."""

from __future__ import annotations

import math

import pytest

from pyrio import Character, Stadium
from pyrio._characters import Ability
from pyrio.geometry import (
    WALL_JUMP_RANGE,
    DiveKind,
    Point,
    clamber,
    dive,
    dive_reach,
    fielder_jump,
    wall_jump,
)

HERE = (0.0, 0.0, 70.0)


# --- jump ----------------------------------------------------------------------


def test_a_standing_jump_goes_straight_up_and_comes_down():
    jump = fielder_jump(Character.MARIO, HERE)
    assert jump.apex == pytest.approx(2.1, abs=1e-5)
    assert jump.top == pytest.approx(2.1 + Character.MARIO.attributes.catch_height, abs=1e-5)
    assert {(x, z) for x, _, z in jump.path} == {(0.0, 70.0)}
    # jumpArray: 0.3 / 0.02 gives 16 up, 6 held, 16 down
    assert len(jump.path) == 1 + 16 + 6 + 16
    assert jump.path[-1][1] == pytest.approx(0.0, abs=1e-5)


def test_a_moving_jump_drifts_the_same_whatever_the_speed():
    slow = fielder_jump(Character.LUIGI, HERE, (0.0, 0.01))
    fast = fielder_jump(Character.LUIGI, HERE, (0.0, 5.0))
    assert slow == fast
    assert slow.apex == pytest.approx(3.8, abs=1e-5)  # Super Jump
    assert slow.path[10][2] == pytest.approx(70.0 + 0.75)


def test_the_jump_catch_zone_runs_from_the_feet_to_the_catch_height():
    jump = fielder_jump(Character.MARIO, HERE)
    top = jump.path.index(max(jump.path, key=lambda p: p[1]))
    assert jump.reaches((0.0, jump.top - 0.01, 70.0), top)
    assert not jump.reaches((0.0, jump.top + 0.01, 70.0), top)
    assert not jump.reaches((0.0, 1.0, 70.0), top)  # under their feet
    assert not jump.reaches((jump.catch_radius + 0.01, 3.0, 70.0), top)


# --- dive ----------------------------------------------------------------------


def test_sliding_catch_starts_sooner_and_counts_the_run_up_more():
    plain = dive_reach(Character.MARIO, 40, sliding_catch=False)
    sliding = dive_reach(Character.MARIO, 40)
    run = plain.running
    assert plain.diving == pytest.approx(run + Character.MARIO.attributes.dive_range)
    assert sliding.diving == pytest.approx(run * 1.2 + Character.MARIO.attributes.dive_range)
    assert (plain.window, sliding.window) == ((6, 45), (6, 60))
    assert not dive_reach(Character.MARIO, 50, sliding_catch=False).is_possible
    assert dive_reach(Character.MARIO, 50).is_possible


def test_the_run_up_accelerates_over_fifteen_frames():
    jogging = Character.MARIO.attributes.jogging_speed
    standing = dive_reach(Character.MARIO, 40, sliding_catch=False)
    moving = dive_reach(Character.MARIO, 40, speed=jogging, sliding_catch=False)
    sprinting = dive_reach(Character.MARIO, 40, speed=jogging, sprint=1.4, sliding_catch=False)
    assert moving.running == pytest.approx(40 * jogging, abs=1e-4)
    # 1/15 + ... + 15/15 is 8 frames' worth in 15 frames
    assert standing.running == pytest.approx(33 * jogging, abs=jogging * 1.01)
    assert sprinting.running == pytest.approx(1.4 * moving.running, abs=1e-4)


def _fly(land: tuple[float, float], frames: int = 120, apex: float = 20.0) -> tuple[Point, ...]:
    """A symmetrical fly ball from home plate to ``land`` (x, z)."""
    return tuple(
        (land[0] * t, 4 * apex * t * (1 - t), land[1] * t)
        for t in (i / frames for i in range(frames + 1))
    )


@pytest.mark.parametrize("character", [Character.MARIO, Character.DK, Character.YOSHI])
def test_a_fly_ball_dive_agrees_with_dive_reach(character: Character):
    until = 40
    reach = dive_reach(character, until - 1)

    def press(distance: float):
        ball = _fly((distance, 70.0))
        return dive(ball, len(ball) - 1 - until, character, HERE)

    just_in = press(reach.diving - 0.01)
    assert just_in is not None
    assert just_in.kind is DiveKind.CATCH
    assert just_in.frames == until - 1
    # the body stops the dive's range short of the ball
    assert just_in.ball is not None
    gap = math.dist(just_in.path[-1], (just_in.ball[0], 0.0, just_in.ball[2]))
    assert gap == pytest.approx(character.attributes.dive_range)
    just_out = press(reach.diving + 0.01)
    assert just_out is not None
    assert just_out.kind is DiveKind.MISS
    assert press(reach.missing + 0.01) is None  # a jump instead


def test_a_press_too_early_is_no_dive_unless_sprinting():
    ball = _fly((6.0, 70.0))
    early = len(ball) - 1 - 50
    assert dive(ball, early, Character.PEACH, HERE) is None
    assert dive(ball, early, Character.DAISY, HERE) is not None  # Sliding Catch
    speed = 1.4 * Character.PEACH.attributes.jogging_speed
    lunge = dive(ball, early, Character.PEACH, HERE, speed=speed, direction=(1.0, 0.0), sprint=1.4)
    assert lunge is not None
    assert lunge.kind is DiveKind.MISS
    assert lunge.frames == 25


def _liner(offset: float, height: float = 1.0, frames: int = 100) -> tuple[Point, ...]:
    """A flat, fast ball straight out past the shortstop's side of second."""
    return tuple((offset, height, 0.9 * i) for i in range(frames + 1))


def test_a_liner_is_dived_for_below_the_line_drive_height():
    spot = (0.0, 0.0, 36.0)
    mario = Character.MARIO
    low = dive(_liner(2.5), 20, mario, spot)
    assert low is not None
    assert low.kind is DiveKind.CATCH
    assert low.frames < 30  # as it goes by, not where it lands
    assert dive(_liner(2.5, height=2.6), 20, mario, spot) is None


def test_a_liner_well_to_the_side_is_not_dived_for():
    # 22.5 degrees at 36 deep is about 15: the angle is what stops it.
    spot = (0.0, 0.0, 36.0)
    wide = tuple((0.5 * i, 1.0, 0.8 * i) for i in range(101))
    assert dive(wide, 20, Character.YOSHI, spot) is None


# --- walls ---------------------------------------------------------------------


def _at_wall(height: float, arrives: int = 60) -> tuple[Point, ...]:
    """A flat ball to centre field, a unit short of Mario Stadium's wall at ``arrives``."""
    speed = (_wall_z() - 1.0) / arrives
    return tuple((0.0, height, speed * i) for i in range(arrives + 60))


def _wall_z() -> float:
    from pyrio.geometry import wall_at

    wall = wall_at(Stadium.MARIO_STADIUM, 0.0)
    assert wall is not None
    return wall.z_at(0.0)


def _press(character: Character, height: float, distance: float = 5.0, before: int = 35):
    return wall_jump(
        Stadium.MARIO_STADIUM,
        _at_wall(height),
        60 - before,
        character,
        (0.0, 0.0, _wall_z() - 1.0 - distance),
        (0.0, 1.0),
    )


def test_a_wall_jump_plants_rises_and_falls():
    stands = Character.MARIO.attributes.catch_height
    jump = _press(Character.MARIO, stands + 5.0)
    assert jump is not None
    assert jump.is_caught
    assert jump.path[15] == pytest.approx(jump.contact)
    assert jump.contact[1] == 2.5
    assert jump.path[jump.frames] == pytest.approx(jump.apex)
    assert jump.apex[1] == pytest.approx(5.0)
    assert max(p[1] for p in jump.path) == pytest.approx(5.0)
    assert jump.path[-1][1] == 0.0
    assert jump.path[-1][2] < jump.apex[2]  # back toward home


def test_a_wall_jump_catches_from_two_and_a_half_to_six_and_a_half_over_the_head():
    for character in Character:
        if Ability.WALL_JUMP not in character.attributes.abilities:
            assert _press(character, 6.0) is None
            continue
        stands = character.attributes.catch_height
        assert _press(character, stands + 2.4) is None
        assert (low := _press(character, stands + 2.6)) is not None
        assert low.is_caught
        assert (high := _press(character, stands + 6.4)) is not None
        assert high.is_caught
        assert (over := _press(character, stands + 6.6)) is not None
        assert not over.is_caught
        assert over.apex[1] == 6.5


def test_a_wall_jump_needs_time_range_and_direction():
    height = Character.MARIO.attributes.catch_height + 4.0
    assert _press(Character.MARIO, height, before=20) is None
    assert _press(Character.MARIO, height, distance=WALL_JUMP_RANGE + 1.5) is None
    spot = (0.0, 0.0, _wall_z() - 5.0)
    away = wall_jump(
        Stadium.MARIO_STADIUM, _at_wall(height), 25, Character.MARIO, spot, (0.0, -1.0)
    )
    assert away is None


def test_clambering_takes_everyone_a_unit_over_the_wall():
    wall_z = _wall_z()
    for character in Character:
        climb = clamber(Stadium.MARIO_STADIUM, character, (0.0, 0.0, wall_z - 3.0), (0.0, 1.0))
        if Ability.CLAMBER not in character.attributes.abilities:
            assert climb is None
            continue
        assert climb is not None
        assert climb.grab_frame == 34
        # Mario Stadium's wall is 4 high in centre; climbing goes in steps of 0.1
        assert climb.highest_catch == pytest.approx(5.0, abs=0.11)
        assert climb.path[climb.top_frame][1] == climb.top
        assert climb.path[-1][1] == 0.0


def test_a_wall_out_of_reach_is_not_clambered():
    deep = _wall_z()
    assert clamber(Stadium.MARIO_STADIUM, Character.DK, (0.0, 0.0, deep - 5.5), (0.0, 1.0)) is None
    assert clamber(Stadium.MARIO_STADIUM, Character.DK, (0.0, 0.0, deep - 3.0), (0.0, -1.0)) is None
