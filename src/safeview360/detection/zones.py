"""Safety zones: the D2 distance of a detection -> GREEN, YELLOW, RED, BLIND or UNKNOWN (D3).

Input: GroundDetection from D2 (ground point, distance to the car RECTANGLE in meters, the
cut_at_bottom flag, or the reason why there is no position). Limits: ZoneDistances from the
vehicle profile (defaults red 0.5 m, yellow 1.5 m; the same on every side and for every class).

Rules, in this order (docs/modules/D-detection.md, "Safety zones (D3)"):
1. No ground position            -> UNKNOWN (never GREEN: "we do not know" is not "safe").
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
from safeview360.detection.ground_position import GroundDetection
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


@dataclass(frozen=True)
class ZoneResult:
    """The zone of one detection, with what it was decided from.

    - zone: the Zone.
    - distance_m: the D2 distance to the car rectangle (meters), None for UNKNOWN.
    - detection: the D2 GroundDetection (label, camera, box, ground point, reason).
    - moved_closer_by_cut: True when cut_at_bottom moved the zone one step closer
      (GREEN -> YELLOW or YELLOW -> RED), so the UI and logs can say why.
    """

    zone: Zone
    distance_m: Optional[float]
    detection: GroundDetection
    moved_closer_by_cut: bool = False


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
    Output: a ZoneResult.
    Why RED is checked before BLIND: a very near object is RED whatever the camera
    coverage, and the area under the car (distance 0) stays RED.
    """
    if item.ground_xy_m is None or item.distance_m is None:
        return ZoneResult(Zone.UNKNOWN, None, item)
    distance = item.distance_m
    if distance <= limits.red_m:
        return ZoneResult(Zone.RED, distance, item)
    if blind_region is not None and blind_region(item.ground_xy_m):
        return ZoneResult(Zone.BLIND, distance, item)
    zone = zone_for_distance(distance, limits)
    if item.cut_at_bottom:
        return ZoneResult(move_one_zone_closer(zone), distance, item, moved_closer_by_cut=True)
    return ZoneResult(zone, distance, item)


def classify_all(
    results: Dict[CameraId, List[GroundDetection]],
    limits: ZoneDistances,
    blind_region: Optional[BlindRegion] = None,
) -> Dict[CameraId, List[ZoneResult]]:
    """Classify every detection of every camera (the output of GroundPositioner.locate_all).

    Output: same cameras and order; every detection is kept (an UNKNOWN is not dropped).
    """
    return {
        camera: [classify(item, limits, blind_region) for item in items]
        for camera, items in results.items()
    }
