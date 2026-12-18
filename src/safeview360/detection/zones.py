"""Safety zones (D3): the D2 result of a detection -> GREEN, YELLOW, RED, BLIND, UNKNOWN, FAULT.

Input: GroundDetection from D2 (ground point, distance to the car RECTANGLE in meters, the
cut_at_bottom flag, or the reason why there is no position). Limits: ZoneDistances from the
vehicle profile (defaults red 0.5 m, yellow 1.5 m; the same on every side and for every class).

Rules, in this order (docs/modules/D-detection.md, "Safety zones (D3)"):
1. No ground position (never GREEN: "we do not know" is not "safe"):
   - "no camera id" or "camera has no calibration"   -> FAULT (a setup or program error).
   - no ground hit AND cut at the image bottom        -> RED: the box fills the bottom of the
     image, the ground closest to the car that this camera can see.
   - no ground hit (not cut), or "too far"            -> UNKNOWN.
2. distance <= red_m             -> RED (also on or under the car, distance 0).
3. point inside the blind region -> BLIND (region given by D5; empty until D5 exists).
4. distance <= yellow_m          -> YELLOW, otherwise GREEN.
5. cut_at_bottom (the true distance may be shorter): a YELLOW becomes RED and a GREEN
   becomes YELLOW. A limit is never relaxed for a cut box.
A distance exactly ON a limit belongs to the closer zone (the safe side).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Callable, Dict, List, Optional, Tuple

from safeview360.core.types import CameraId
from safeview360.detection.ground_position import (
    REASON_NO_CALIBRATION,
    REASON_NO_CAMERA,
    REASON_NO_GROUND_HIT,
    GroundDetection,
)
from safeview360.vehicle.zone_distances import ZoneDistances

# A blind region answers one question: is this ground point (x, y in meters, vehicle frame)
# in an area that no camera sees well? D5 builds it from the calibration coverage.
BlindRegion = Callable[[Tuple[float, float]], bool]


class Zone(Enum):
    """Zone of one detection. The value is the text shown in logs and the UI."""

    GREEN = "green"  # farther than the yellow limit
    YELLOW = "yellow"  # near: warning
    RED = "red"  # very near: alarm (D4)
    BLIND = "blind"  # in the blind region (D5): alarm like RED (D4)
    UNKNOWN = "unknown"  # no ground position: never treated as safe (D4)
    FAULT = "fault"  # no camera id or no calibration: a setup error, not a seen position


# D2 reasons that mean the program or the setup is wrong (not "the object is somewhere").
FAULT_REASONS = (REASON_NO_CAMERA, REASON_NO_CALIBRATION)


@dataclass(frozen=True)
class ZoneResult:
    """The zone of one detection, with what it was decided from.

    - zone: the Zone.
    - distance_m: the D2 distance to the car rectangle (meters); None when D2 found no
      ground position (UNKNOWN, FAULT, and RED for a cut box without a ground hit).
    - detection: the D2 GroundDetection (label, camera, box, ground point, reason).
    - moved_closer_by_cut: True when cut_at_bottom made the zone closer (GREEN -> YELLOW,
      YELLOW -> RED, or no ground hit -> RED), so the UI and logs can say why.
    """

    zone: Zone
    distance_m: Optional[float]
    detection: GroundDetection
    moved_closer_by_cut: bool = False

    def __post_init__(self) -> None:
        """Raise ValueError unless the zone agrees with the D2 result it was made from.

        Checks: distance_m is the D2 distance (same number, or both None); a zone that needs a
        position (GREEN, YELLOW, BLIND) has one; UNKNOWN and FAULT have none; FAULT exactly for
        the setup-error reasons; RED without a position only for a cut box without a ground hit;
        moved_closer_by_cut only for a cut box that ended YELLOW or RED.
        Why: D4 and the UI read only `zone`; a zone that contradicts its data (for example
        UNKNOWN with a distance) would make the alarm and the picture disagree.
        """
        item = self.detection
        if self.distance_m != item.distance_m:
            raise ValueError(
                f"distance_m {self.distance_m} differs from the D2 distance {item.distance_m}"
            )
        if item.ground_xy_m is None:
            expected = zone_without_position(item)
            if self.zone is not expected:
                raise ValueError(
                    f"A detection without a ground position ({item.no_position_reason}, "
                    f"cut {item.cut_at_bottom}) must be {expected.name}, got {self.zone.name}"
                )
        elif self.zone in (Zone.UNKNOWN, Zone.FAULT):
            raise ValueError(f"A detection with a ground position cannot be {self.zone.name}")
        if self.moved_closer_by_cut and not (
            item.cut_at_bottom and self.zone in (Zone.YELLOW, Zone.RED)
        ):
            raise ValueError("moved_closer_by_cut needs a cut box that ended YELLOW or RED")


def zone_for_distance(distance_m: float, limits: ZoneDistances) -> Zone:
    """Return RED, YELLOW or GREEN for a distance (meters) to the car rectangle.

    A distance exactly on a limit goes to the closer zone: 0.5 m with red 0.5 is RED.
    Why the closer zone: distances are approximate (flat-ground guess), so a tie is
    decided on the safe side.
    """
    if distance_m <= limits.red_m:
        return Zone.RED
    if distance_m <= limits.yellow_m:
        return Zone.YELLOW
    return Zone.GREEN


def move_one_zone_closer(zone: Zone) -> Zone:
    """GREEN -> YELLOW, YELLOW -> RED; any other zone is returned unchanged.

    Why: used for boxes cut at the image bottom, whose true distance may be shorter.
    """
    if zone is Zone.GREEN:
        return Zone.YELLOW
    if zone is Zone.YELLOW:
        return Zone.RED
    return zone


def classify(
    item: GroundDetection,
    limits: ZoneDistances,
    blind_region: Optional[BlindRegion] = None,
) -> ZoneResult:
    """Decide the zone of one D2 detection (rules in the file header).

    Inputs: item = a GroundDetection from D2; limits = profile.zone_distances();
    blind_region = from D5, or None (no blind region known yet: nothing is BLIND).
    Output: a ZoneResult. Never GREEN without a ground position.
    Why RED is checked before BLIND: a very near object is RED whatever the camera
    coverage, and the area under the car (distance 0) stays RED.
    """
    if item.ground_xy_m is None or item.distance_m is None:
        zone = zone_without_position(item)
        return ZoneResult(zone, None, item, moved_closer_by_cut=zone is Zone.RED)
    distance = item.distance_m
    if distance <= limits.red_m:
        return ZoneResult(Zone.RED, distance, item)
    if blind_region is not None and blind_region(item.ground_xy_m):
        return ZoneResult(Zone.BLIND, distance, item)
    zone = zone_for_distance(distance, limits)
    if item.cut_at_bottom:
        return ZoneResult(move_one_zone_closer(zone), distance, item, moved_closer_by_cut=True)
    return ZoneResult(zone, distance, item)


def zone_without_position(item: GroundDetection) -> Zone:
    """Zone of a detection that D2 could not place on the ground (rule 1 in the header).

    Output: FAULT, RED or UNKNOWN (only the Zone, so ZoneResult can use it for its check).

    Why a cut box without a ground hit is RED: on a fisheye, the bottom corners of the image are
    outside the valid lens area but show ground right beside the car corners. A box that fills
    the bottom of the image there is as close as this camera can see, so it must not wait as
    UNKNOWN (UNKNOWN never starts an alarm).
    """
    if item.no_position_reason in FAULT_REASONS:
        return Zone.FAULT
    if item.cut_at_bottom and item.no_position_reason == REASON_NO_GROUND_HIT:
        return Zone.RED
    return Zone.UNKNOWN


def classify_all(
    results: Dict[CameraId, List[GroundDetection]],
    limits: ZoneDistances,
    blind_region: Optional[BlindRegion] = None,
) -> Dict[CameraId, List[ZoneResult]]:
    """Classify every detection of every camera (the output of GroundPositioner.locate_all).

    Output: same cameras and order; every detection is kept (UNKNOWN and FAULT included).
    """
    return {
        camera: [classify(item, limits, blind_region) for item in items]
        for camera, items in results.items()
    }
