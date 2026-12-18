"""Tests for detection/zones.py: every zone boundary, the cut rule, UNKNOWN and BLIND.

Synthetic D2 results only. Fake car: 4.0 m long, 2.0 m wide, so its rectangle goes from
x = -1.0 to +1.0 and y = -2.0 to +2.0. A point straight in front at (0, 2.0 + d) is exactly
d meters from the front bumper, and a point at (1.0 + d, 0) is d meters from the right side.
"""

from typing import Optional, Tuple

import numpy as np
import pytest

from safeview360.core.types import CameraId
from safeview360.detection.detector import Detection
from safeview360.detection.ground_position import (
    REASON_NO_CALIBRATION,
    REASON_NO_CAMERA,
    REASON_NO_GROUND_HIT,
    REASON_TOO_FAR,
    GroundDetection,
    distance_to_footprint_m,
)
from safeview360.detection.zones import (
    ZONE_RANK,
    Zone,
    ZoneResult,
    classify,
    classify_all,
    move_one_zone_closer,
    zone_for_distance,
)
from safeview360.vehicle.profile import VehicleProfile
from safeview360.vehicle.zone_distances import ZoneDistances

PROFILE = VehicleProfile(
    name="test car",
    length_m=4.0,
    width_m=2.0,
    wheelbase_m=2.4,
    front_overhang_m=0.8,
    rear_overhang_m=0.8,
)
DEFAULTS = ZoneDistances()  # red 0.5 m, yellow 1.5 m
SMALL_STEP_M = 0.01  # "just inside" / "just outside" a limit


def at(point: Tuple[float, float], cut: bool = False) -> GroundDetection:
    """A D2 result with a ground point; the distance is measured like D2 does it."""
    distance = distance_to_footprint_m(point, PROFILE.footprint_corners_m())
    detection = Detection("person", 0.9, (10.0, 10.0, 20.0, 40.0), CameraId.FRONT, point)
    return GroundDetection(detection, distance, cut, None)


def no_position(reason: str, cut: bool = False) -> GroundDetection:
    """A D2 result without a ground position."""
    detection = Detection("person", 0.9, (10.0, 10.0, 20.0, 40.0), CameraId.FRONT)
    return GroundDetection(detection, None, cut, reason)


def in_front(d: float) -> Tuple[float, float]:
    """Ground point d meters in front of the front bumper (y = 2.0 + d)."""
    return (0.0, 2.0 + d)


@pytest.mark.parametrize(
    "distance, zone",
    [
        (0.0, Zone.RED),  # on the car edge
        (0.49, Zone.RED),  # just inside red
        (0.5, Zone.RED),  # exactly on the red limit: the closer zone
        (0.51, Zone.YELLOW),  # just outside red
        (1.49, Zone.YELLOW),  # just inside yellow
        (1.5, Zone.YELLOW),  # exactly on the yellow limit: the closer zone
        (1.51, Zone.GREEN),  # just outside yellow
        (19.9, Zone.GREEN),  # far (D2 keeps up to 20 m)
    ],
)
def test_zone_for_distance_boundaries(distance, zone):
    """Default limits: <= 0.5 m RED, <= 1.5 m YELLOW, farther GREEN."""
    assert zone_for_distance(distance, DEFAULTS) is zone


@pytest.mark.parametrize(
    "limit_m, inside, outside", [(1.0, Zone.RED, Zone.YELLOW), (3.0, Zone.YELLOW, Zone.GREEN)]
)
def test_profile_limits_are_used(limit_m, inside, outside):
    """Limits from a profile zones block (1.0 / 3.0 m) move the boundaries."""
    limits = ZoneDistances(red_m=1.0, yellow_m=3.0)
    assert zone_for_distance(limit_m - SMALL_STEP_M, limits) is inside
    assert zone_for_distance(limit_m, limits) is inside
    assert zone_for_distance(limit_m + SMALL_STEP_M, limits) is outside


def test_zones_are_in_order_as_distance_grows():
    """Walking away from the car, the zone only goes RED -> YELLOW -> GREEN, never back."""
    zones = [zone_for_distance(step * 0.05, DEFAULTS) for step in range(0, 61)]  # 0 to 3 m
    ranks = [ZONE_RANK[zone] for zone in zones]
    assert ranks == sorted(ranks)
    assert set(zones) == {Zone.RED, Zone.YELLOW, Zone.GREEN}


def test_classify_uses_the_distance_to_the_rectangle_not_the_centre():
    """(2.2, 0) is 2.2 m from the centre but 1.2 m from the right side: YELLOW, not GREEN."""
    result = classify(at((2.2, 0.0)), DEFAULTS)
    assert result.distance_m == pytest.approx(1.2)
    assert result.zone is Zone.YELLOW


def test_classify_near_a_corner_uses_pythagoras():
    """(1.3, 2.4) is 0.3 m right and 0.4 m in front of the corner: 0.5 m, exactly RED."""
    result = classify(at((1.3, 2.4)), DEFAULTS)
    assert result.distance_m == pytest.approx(0.5)
    assert result.zone is Zone.RED


def test_point_under_the_car_is_red():
    """A ground point inside the rectangle has distance 0 and is RED."""
    assert classify(at((0.0, 0.0)), DEFAULTS).zone is Zone.RED


@pytest.mark.parametrize(
    "d, normal, cut",
    [
        (0.3, Zone.RED, Zone.RED),  # RED stays RED
        (1.0, Zone.YELLOW, Zone.RED),  # YELLOW -> RED
        (1.51, Zone.GREEN, Zone.YELLOW),  # GREEN -> YELLOW
        (10.0, Zone.GREEN, Zone.YELLOW),  # even far: one step closer
    ],
)
def test_cut_at_bottom_moves_one_zone_closer(d, normal, cut):
    """A box cut at the image bottom may be closer than its number: one zone closer."""
    assert classify(at(in_front(d)), DEFAULTS).zone is normal
    result = classify(at(in_front(d), cut=True), DEFAULTS)
    assert result.zone is cut
    assert result.moved_closer_by_cut is (normal is not cut)


def test_cut_never_relaxes_a_zone():
    """For every distance, the cut zone is the same or closer than the normal zone."""
    for step in range(0, 61):
        point = in_front(step * 0.05)
        normal = classify(at(point), DEFAULTS).zone
        cut = classify(at(point, cut=True), DEFAULTS).zone
        assert ZONE_RANK[cut] <= ZONE_RANK[normal]


def test_move_one_zone_closer_keeps_other_zones():
    """RED, BLIND and UNKNOWN are not changed by the cut rule."""
    for zone in (Zone.RED, Zone.BLIND, Zone.UNKNOWN):
        assert move_one_zone_closer(zone) is zone


@pytest.mark.parametrize(
    "reason, cut, zone",
    [
        (REASON_NO_GROUND_HIT, False, Zone.UNKNOWN),
        (REASON_NO_GROUND_HIT, True, Zone.RED),  # fills the closest ground the camera sees
        (REASON_TOO_FAR, False, Zone.UNKNOWN),
        (REASON_TOO_FAR, True, Zone.UNKNOWN),  # too far stays UNKNOWN, even when cut
        (REASON_NO_CAMERA, False, Zone.FAULT),
        (REASON_NO_CAMERA, True, Zone.FAULT),
        (REASON_NO_CALIBRATION, False, Zone.FAULT),
        (REASON_NO_CALIBRATION, True, Zone.FAULT),
    ],
)
def test_no_position_is_never_green(reason, cut, zone):
    """Without a ground position: FAULT (setup error), RED (cut, no ground hit) or UNKNOWN."""
    result = classify(no_position(reason, cut), DEFAULTS)
    assert result.zone is zone
    assert result.distance_m is None
    assert result.moved_closer_by_cut is (zone is Zone.RED)
    assert result.detection.no_position_reason == reason


def blind_right_side(point: Tuple[float, float]) -> bool:
    """Fake D5 blind region: the strip 0 to 3 m right of the car side, beside the car."""
    x, y = point
    return 1.0 <= x <= 4.0 and -2.0 <= y <= 2.0


@pytest.mark.parametrize(
    "point, zone",
    [
        ((1.3, 0.0), Zone.RED),  # 0.3 m: very near stays RED, even in the blind strip
        ((2.0, 0.0), Zone.BLIND),  # 1.0 m, would be YELLOW: BLIND
        ((3.5, 0.0), Zone.BLIND),  # 2.5 m, would be GREEN: BLIND
        ((5.0, 0.0), Zone.GREEN),  # 4.0 m, outside the strip
        ((-2.0, 0.0), Zone.YELLOW),  # left side, not blind
    ],
)
def test_blind_region(point, zone):
    """Inside the blind region a non-RED point is BLIND; RED is decided first."""
    assert classify(at(point), DEFAULTS, blind_right_side).zone is zone


def test_no_blind_region_means_nothing_is_blind():
    """Until D5 gives a region (None), no detection is BLIND."""
    assert classify(at((3.5, 0.0)), DEFAULTS, None).zone is Zone.GREEN


def test_blind_stays_blind_when_cut():
    """A cut box in the blind region stays BLIND (already an alarm zone)."""
    assert classify(at((3.5, 0.0), cut=True), DEFAULTS, blind_right_side).zone is Zone.BLIND


def test_unknown_is_not_put_in_the_blind_region():
    """Without a position the blind region is not asked (there is no point to ask about)."""

    def must_not_be_called(point: Tuple[float, float]) -> bool:
        raise AssertionError("blind region called without a ground point")

    assert classify(no_position(REASON_NO_GROUND_HIT), DEFAULTS, must_not_be_called).zone is (
        Zone.UNKNOWN
    )


def test_classify_all_keeps_every_detection_in_order():
    """All cameras and all detections are kept, UNKNOWN included, in the same order."""
    results = {
        CameraId.FRONT: [at(in_front(0.2)), no_position(REASON_TOO_FAR), at(in_front(5.0))],
        CameraId.BACK: [],
    }
    zones = classify_all(results, DEFAULTS)
    assert list(zones) == [CameraId.FRONT, CameraId.BACK]
    assert [r.zone for r in zones[CameraId.FRONT]] == [Zone.RED, Zone.UNKNOWN, Zone.GREEN]
    assert zones[CameraId.BACK] == []
    first: Optional[ZoneResult] = zones[CameraId.FRONT][0]
    assert first is not None and first.detection is results[CameraId.FRONT][0]


@pytest.mark.parametrize(
    "zone, distance, item, cut_flag",
    [
        (Zone.UNKNOWN, 1.0, at(in_front(1.0)), False),  # UNKNOWN with a position
        (Zone.RED, None, at(in_front(0.2)), False),  # distance missing
        (Zone.RED, 0.3, at(in_front(0.2)), False),  # distance differs from D2
        (Zone.FAULT, 0.2, at(in_front(0.2)), False),  # FAULT with a position
        (Zone.GREEN, None, no_position(REASON_TOO_FAR), False),  # GREEN without a position
        (Zone.RED, None, no_position(REASON_NO_GROUND_HIT), False),  # RED, not cut
        (Zone.UNKNOWN, None, no_position(REASON_NO_CAMERA), False),  # should be FAULT
        (Zone.FAULT, None, no_position(REASON_TOO_FAR), False),  # should be UNKNOWN
        (Zone.YELLOW, 1.0, at(in_front(1.0)), True),  # moved by cut, but not cut
        (Zone.GREEN, 5.0, at(in_front(5.0), cut=True), True),  # moved by cut, but GREEN
    ],
)
def test_zone_result_refuses_contradictions(zone, distance, item, cut_flag):
    """A ZoneResult whose zone contradicts its D2 data is refused."""
    with pytest.raises(ValueError):
        ZoneResult(zone, distance, item, moved_closer_by_cut=cut_flag)


def test_every_classify_result_passes_its_own_checks():
    """classify() only builds consistent results (the checks run in ZoneResult itself)."""
    items = [at(in_front(step * 0.25), cut) for step in range(12) for cut in (False, True)]
    reasons = (REASON_NO_GROUND_HIT, REASON_TOO_FAR, REASON_NO_CAMERA, REASON_NO_CALIBRATION)
    items += [no_position(reason, cut) for reason in reasons for cut in (False, True)]
    for item in items:
        result = classify(item, DEFAULTS, blind_right_side)
        assert result.distance_m == item.distance_m


def test_zone_rank_order():
    """RED and BLIND are the most dangerous, then YELLOW, then GREEN; UNKNOWN and FAULT unranked."""
    assert ZONE_RANK[Zone.RED] == ZONE_RANK[Zone.BLIND] < ZONE_RANK[Zone.YELLOW]
    assert ZONE_RANK[Zone.YELLOW] < ZONE_RANK[Zone.GREEN]
    assert Zone.UNKNOWN not in ZONE_RANK and Zone.FAULT not in ZONE_RANK


@pytest.mark.parametrize("answer", [None, 1, "yes"])
def test_blind_region_must_return_a_bool(answer):
    """A forgotten return (None) or a non-bool answer is refused, not read as "not blind"."""
    with pytest.raises(TypeError, match="True or False"):
        classify(at((3.5, 0.0)), DEFAULTS, lambda point: answer)


def test_blind_region_numpy_bool_is_accepted():
    """numpy's bool (what a mask lookup gives) counts as a real bool."""
    assert classify(at((3.5, 0.0)), DEFAULTS, lambda point: np.bool_(True)).zone is Zone.BLIND


def test_blind_region_errors_are_passed_on():
    """An error inside the blind-region function is not hidden."""

    def broken(point: Tuple[float, float]) -> bool:
        raise RuntimeError("coverage map broken")

    with pytest.raises(RuntimeError, match="coverage map broken"):
        classify_all({CameraId.FRONT: [at((3.5, 0.0))]}, DEFAULTS, broken)
