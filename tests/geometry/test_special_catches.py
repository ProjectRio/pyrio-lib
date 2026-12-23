"""Suction, Magical Catch, Tongue Catch and running with the ball."""

from __future__ import annotations

import itertools
import math

import pytest

from pyrio import Ability, Character, Position, Stadium
from pyrio.geometry import CatchKind, DiveKind, attempt_catch, carry_path, dive, dive_reach


def _fly(x: float, z: float, frames: int = 100, apex: float = 24.0):
    return [
        (x * n / frames, 4 * apex * (n / frames) * (1 - n / frames), z * n / frames)
        for n in range(frames + 1)
    ]


def _dive(character: Character, early: int = 35):
    flight = _fly(0.0, 60.0)
    reach = dive_reach(character, early - 1).diving
    return flight, dive(flight, 100 - early, character, (reach - 0.05, 0.0, 60.0))


def test_suction_brings_the_ball_in_without_a_step():
    flight, tried = _dive(Character.BIRDO)
    assert tried is not None
    assert tried.kind is DiveKind.CATCH
    assert set(tried.path) == {tried.path[0]}
    assert tried.held_from == 24  # 10 frames before the catch, 34 after the press
    assert tried.frames == 34
    assert tried.held_path[0] == flight[65 + 24]
    assert tried.held_path[-1] == pytest.approx(tried.ball)
    assert len(tried.held_path) == 11


def test_magical_catch_takes_45_frames():
    _, tried = _dive(Character.MAGIKOOPA_B)
    assert tried is not None
    assert tried.kind is DiveKind.CATCH
    assert set(tried.path) == {tried.path[0]}
    assert tried.held_from == 24
    assert tried.frames == 24 + 45
    assert tried.ball is not None
    x, y, z = tried.ball
    assert math.hypot(x - tried.path[0][0], z - tried.path[0][2]) == pytest.approx(0.8)
    assert y == 0.3


def test_a_late_press_takes_hold_at_once():
    for character, frames in ((Character.BIRDO, 7), (Character.MAGIKOOPA_B, 45)):
        _, tried = _dive(character, early=8)
        assert tried is not None
        assert tried.held_from == 0
        assert tried.frames == frames


def test_tongue_catch_is_an_ordinary_dive():
    assert Ability.TONGUE_CATCH in Character.YOSHI.attributes.abilities
    _, tried = _dive(Character.YOSHI)
    assert tried is not None
    assert tried.held_from is None
    assert tried.path[0] != tried.path[-1]


@pytest.mark.parametrize("character", [Character.BIRDO, Character.MAGIKOOPA_R])
def test_a_missed_special_dive_goes_nowhere(character: Character):
    flight = _fly(0.0, 60.0)
    reach = dive_reach(character, 34)
    tried = dive(flight, 65, character, (reach.diving + 1.0, 0.0, 60.0))
    assert tried is not None
    assert tried.kind is DiveKind.MISS
    assert set(tried.path) == {tried.path[0]}


def test_attempts_follow_the_ball_to_the_catch():
    seen: set[CatchKind | None] = set()
    for x in range(20):
        flight = _fly(float(x), 76.0, frames=110)
        attempt = attempt_catch(
            Stadium.MARIO_STADIUM, flight, Character.MAGIKOOPA_B, Position.CENTER_FIELD
        )
        seen.add(attempt.kind)
        assert len(attempt.ball_path) == attempt.frame + 1
        assert attempt.ball_path[-1] == attempt.ball
        if attempt.is_caught:
            assert len(attempt.path) == attempt.frame + 1
        if attempt.kind is CatchKind.DIVE:
            assert attempt.frame > 110  # caught after it would have landed
    assert CatchKind.DIVE in seen


def test_running_with_the_ball():
    start, target = (0.0, 0.0, 60.0), (0.0, 0.0, 39.0)
    monty = carry_path(Character.MONTY, start, target)
    steps = [a[2] - b[2] for a, b in itertools.pairwise(monty)]
    assert steps[:6] == [0.0] * 6
    assert steps[6] > 0.0
    assert max(steps) == pytest.approx(2.25 * Character.MONTY.attributes.jogging_speed)
    mario = carry_path(Character.MARIO, start, target)
    slow = [a[2] - b[2] for a, b in itertools.pairwise(mario)]
    assert max(slow) == pytest.approx(Character.MARIO.attributes.jogging_speed)
    assert mario[-1] == monty[-1] == target
    assert len(monty) < len(mario)
    assert carry_path(Character.MARIO, start, start)[-1] == start
