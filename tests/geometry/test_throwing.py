"""Throws, from the game's throw setup."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from pyrio import Character, Position, Stadium
from pyrio.geometry import (
    BASE_LOCATIONS,
    FIELDER_START_LOCATIONS,
    throw_flight,
    throw_path,
    throw_release,
    throw_speed_type,
    wide_throw_target,
)

_SS = FIELDER_START_LOCATIONS[Position.SHORTSTOP]
_FROM_SHORT = (_SS[0], 1.0, _SS[2])
_FIRST = BASE_LOCATIONS[1]


def test_throw_speed_follows_the_arm():
    # throwSpeedArray, interpolated by tens, over 200.
    assert Character.MARIO.attributes.throwing_power == 60
    assert Character.MARIO.attributes.throw_speed == 0.625  # 125 / 200
    assert Character.DK.attributes.throw_speed == pytest.approx(0.65)  # 130 / 200
    assert Character.MARIO.attributes.with_superstar().throw_speed == pytest.approx(0.8)


def test_a_throw_across_the_diamond():
    throw = throw_flight(Character.MARIO, Character.LUIGI, _FROM_SHORT, _FIRST)
    assert throw.speed == 0.625
    assert throw.distance == pytest.approx(34.24, abs=0.01)
    assert throw.frames is not None
    assert 50 < throw.frames < 70
    assert 0.0 < throw.angle < 0.3


def test_a_flick_and_chemistry_each_speed_it_up():
    normal = throw_flight(Character.MARIO, Character.LUIGI, _FROM_SHORT, _FIRST)
    flicked = throw_flight(Character.MARIO, Character.LUIGI, _FROM_SHORT, _FIRST, is_flicked=True)
    both = throw_flight(
        Character.MARIO, Character.LUIGI, _FROM_SHORT, _FIRST, is_flicked=True, is_chemistry=True
    )
    assert flicked.speed == pytest.approx(normal.speed * 1.1)
    assert both.speed == pytest.approx(normal.speed * 1.2)
    assert normal.frames is not None
    assert flicked.frames is not None
    assert both.frames is not None
    assert normal.frames > flicked.frames > both.frames


def test_a_slow_receiver_gets_a_slower_loftier_throw():
    quick = throw_flight(Character.MARIO, Character.LUIGI, _FROM_SHORT, _FIRST)
    waited = throw_flight(Character.MARIO, Character.LUIGI, _FROM_SHORT, _FIRST, receiver_frames=70)
    assert waited.speed < quick.speed
    assert waited.frames is not None
    assert quick.frames is not None
    assert waited.frames > quick.frames


def test_laser_beam():
    home = BASE_LOCATIONS[0]
    plain = throw_flight(Character.DK, Character.MARIO, _FROM_SHORT, home)
    laser = throw_flight(Character.DK, Character.MARIO, _FROM_SHORT, home, is_laser=True)
    assert laser.speed == pytest.approx(plain.speed * 1.3)
    with pytest.raises(ValueError, match="Laser Beam"):
        throw_flight(Character.MARIO, Character.LUIGI, _FROM_SHORT, home, is_laser=True)


def test_a_throw_that_cannot_carry_lands_short():
    cf = FIELDER_START_LOCATIONS[Position.CENTER_FIELD]
    throw = throw_flight(Character.MARIO, Character.MARIO, (cf[0], 1.0, cf[2]), BASE_LOCATIONS[0])
    assert throw.frames is None
    with pytest.raises(ValueError, match="receiver_frames"):
        throw_flight(Character.MARIO, Character.MARIO, _FROM_SHORT, _FIRST, receiver_frames=-1)


def test_softer_throws():
    normal = throw_flight(Character.MARIO, Character.LUIGI, _FROM_SHORT, _FIRST)
    eased = throw_flight(Character.MARIO, Character.LUIGI, _FROM_SHORT, _FIRST, speed_type=4)
    assert eased.speed == pytest.approx(normal.speed * 0.9)
    lob = throw_flight(Character.MARIO, Character.LUIGI, _FROM_SHORT, _FIRST, speed_type=7)
    assert lob.speed == pytest.approx(0.35)  # 34 away: the long lob
    toss = throw_flight(Character.MARIO, Character.LUIGI, _FROM_SHORT, _FIRST, speed_type=8)
    assert toss.speed == pytest.approx(0.25)
    # A chemistry throw speeds up only a full-speed throw or faster; a flick speeds up any.
    chem = throw_flight(
        Character.MARIO, Character.LUIGI, _FROM_SHORT, _FIRST, speed_type=4, is_chemistry=True
    )
    assert chem.speed == eased.speed
    flick = throw_flight(
        Character.MARIO, Character.LUIGI, _FROM_SHORT, _FIRST, speed_type=4, is_flicked=True
    )
    assert flick.speed == normal.speed
    with pytest.raises(ValueError, match="speed_type"):
        throw_flight(Character.MARIO, Character.LUIGI, _FROM_SHORT, _FIRST, speed_type=11)


class _NoGlove:
    """The receiver a throw to the cutoff man is aimed at: none, with no catch height."""

    class attributes:  # noqa: N801
        catch_height = 0.0


def test_throws_match_the_game():
    # Throws the game made in Bullpen traces: its own speed, angle and frame estimate.
    data = json.loads(
        (Path(__file__).parent.parent / "fixtures" / "bullpen_throws.json").read_text()
    )
    assert len(data["throws"]) > 10
    for throw in data["throws"]:
        receiver = Character(throw["receiver"]) if throw["receiver"] is not None else _NoGlove
        flight = throw_flight(
            Character(throw["thrower"]),
            receiver,  # pyright: ignore[reportArgumentType]
            tuple(throw["start"]),
            tuple(throw["target"]),
            speed_type=throw["speed_type"],
            receiver_frames=throw["receiver_frames"],
        )
        game = throw["game"]
        assert flight.speed == pytest.approx(game["speed"], abs=1e-4), throw
        assert flight.angle == pytest.approx(game["angle"], abs=1e-4), throw
        assert flight.frames == (None if game["frames"] == 600 else game["frames"]), throw


def test_a_flick_with_the_ball_in_hand_comes_in_low():
    target = _FIRST
    buffered = throw_flight(Character.MARIO, Character.LUIGI, _FROM_SHORT, target, is_flicked=True)
    in_hand = throw_flight(
        Character.MARIO, Character.LUIGI, _FROM_SHORT, target, is_flicked=True, is_in_hand=True
    )
    assert in_hand.speed == buffered.speed
    assert in_hand.angle <= buffered.angle
    steal = throw_flight(
        Character.MARIO,
        Character.LUIGI,
        _FROM_SHORT,
        target,
        is_flicked=True,
        is_in_hand=True,
        is_steal=True,
    )
    assert steal.speed == pytest.approx(in_hand.speed * 1.22)
    with pytest.raises(ValueError, match="is_in_hand"):
        throw_flight(Character.MARIO, Character.LUIGI, _FROM_SHORT, target, is_in_hand=True)
    with pytest.raises(ValueError, match="is_steal"):
        throw_flight(Character.MARIO, Character.LUIGI, _FROM_SHORT, target, is_steal=True)


def test_the_path_arrives_when_the_game_says():
    # The flown throw and the frames the game counted in its search, for its own throws.
    data = json.loads(
        (Path(__file__).parent.parent / "fixtures" / "bullpen_throws.json").read_text()
    )
    flown = 0
    for throw in data["throws"]:
        receiver = Character(throw["receiver"]) if throw["receiver"] is not None else _NoGlove
        start, target = tuple(throw["start"]), tuple(throw["target"])
        flight = throw_flight(
            Character(throw["thrower"]),
            receiver,  # pyright: ignore[reportArgumentType]
            start,
            target,
            speed_type=throw["speed_type"],
            receiver_frames=throw["receiver_frames"],
        )
        ball = throw_path(Stadium.MARIO_STADIUM, flight, start, target)
        assert ball.path[0] == start
        after = throw["game"]["velocity_after_release"]
        step = [b - a for a, b in zip(ball.path[0], ball.path[1], strict=True)]
        assert step == pytest.approx(after, abs=1e-3), throw
        if flight.frames is not None:
            assert ball.is_there
            assert not ball.bounces
            assert ball.frames == flight.frames
            flown += 1
    assert flown > 5


def test_a_short_throw_bounces_in():
    cf = FIELDER_START_LOCATIONS[Position.CENTER_FIELD]
    start, home = (cf[0], 1.5, cf[2]), BASE_LOCATIONS[0]
    ball = throw_path(
        Stadium.MARIO_STADIUM,
        throw_flight(Character.MARIO, Character.MARIO, start, home),
        start,
        home,
    )
    assert ball.bounces
    assert min(point[1] for point in ball.path) > 0.0
    assert ball.path[-1][2] < start[2]


def test_release():
    short = throw_release(Character.MARIO, _FROM_SHORT, _FIRST)
    assert (short.windup, short.animation, short.is_long) == (6, 7, False)
    assert short.frames == 13
    # Quick Throw has no windup, but the same animation.
    assert throw_release(Character.PEACH, _FROM_SHORT, _FIRST).windup == 0
    cf = FIELDER_START_LOCATIONS[Position.CENTER_FIELD]
    deep = throw_release(Character.MARIO, cf, BASE_LOCATIONS[2])
    assert (deep.windup, deep.is_long) == (12, True)
    assert deep.animation == 30
    assert throw_release(Character.MARIO, _FROM_SHORT, _FIRST, speed_type=8).animation == 5


def test_speed_type():
    at = BASE_LOCATIONS[2]

    def away(distance: float):
        return (at[0], 1.0, at[2] - distance)

    assert [throw_speed_type(away(d), at) for d in (5.0, 9.0, 20.0)] == [8, 5, 3]
    assert [throw_speed_type(away(d), at, is_runner_going=False) for d in (12.0, 20.0)] == [7, 5]
    outfield = FIELDER_START_LOCATIONS[Position.CENTER_FIELD]
    assert throw_speed_type(outfield, at, is_runner_going=False) == 3


def test_wide_throws():
    length = math.hypot(_FIRST[0] - _FROM_SHORT[0], _FIRST[2] - _FROM_SHORT[2])
    for offset, degrees in ((0.0, 5.625), (1.0, 8.4375), (-1.0, 8.4375)):
        wide = wide_throw_target(_FROM_SHORT, _FIRST, offset)
        assert math.dist(wide[::2], _FROM_SHORT[::2]) == pytest.approx(length)
        miss = 2 * length * math.sin(math.radians(degrees) / 2)
        assert math.dist(wide[::2], _FIRST[::2]) == pytest.approx(miss)
    with pytest.raises(ValueError, match="offset"):
        wide_throw_target(_FROM_SHORT, _FIRST, 2.0)
