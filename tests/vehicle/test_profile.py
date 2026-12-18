"""Tests for VehicleProfile: validate, from_dict, load and save.

All profiles here are small and fake (a 4 m toy car). No dataset is needed.
"""

import json
from pathlib import Path
from typing import Any, Dict

import pytest

from safeview360.vehicle.profile import VehicleProfile, VehicleProfileError, ZoneDistances


def fake_profile_data() -> Dict[str, Any]:
    """A valid profile as it looks in the JSON file: 1.0 + 2.0 + 1.0 = 4.0 m long."""
    return {
        "schema_version": 1,
        "name": "Fake car",
        "description": "fake numbers for tests",
        "length_m": 4.0,
        "width_m": 1.8,
        "height_m": 1.5,
        "wheelbase_m": 2.0,
        "front_overhang_m": 1.0,
        "rear_overhang_m": 1.0,
        "track_width_m": 1.6,
    }


def write_json(tmp_path: Path, data: Dict[str, Any]) -> Path:
    """Write data to car.json in tmp_path and return the path."""
    path = tmp_path / "car.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_load_valid_file(tmp_path: Path):
    """The fake data loads and every field arrives."""
    profile = VehicleProfile.load(write_json(tmp_path, fake_profile_data()))
    assert profile.name == "Fake car"
    assert profile.length_m == 4.0
    assert profile.track_width_m == 1.6


def test_save_then_load_round_trip(tmp_path: Path):
    """save() then load() gives back the same profile."""
    original = VehicleProfile.from_dict(fake_profile_data())
    path = tmp_path / "out.json"
    original.save(path)
    assert VehicleProfile.load(path) == original


def test_optional_fields_may_be_missing(tmp_path: Path):
    """Without description, height and track width the profile is still valid."""
    data = fake_profile_data()
    for key in ("description", "height_m", "track_width_m"):
        del data[key]
    profile = VehicleProfile.load(write_json(tmp_path, data))
    assert profile.height_m is None
    assert profile.track_width_m is None
    assert profile.description == ""


def test_unknown_numbers_are_saved_as_null(tmp_path: Path):
    """An unknown height is written as null (the field stays visible) and loads back as None."""
    data = fake_profile_data()
    data["height_m"] = None
    path = tmp_path / "out.json"
    VehicleProfile.from_dict(data).save(path)
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["height_m"] is None
    assert VehicleProfile.load(path).height_m is None


def test_missing_schema_version(tmp_path: Path):
    """A file without schema_version gets a clear message."""
    data = fake_profile_data()
    del data["schema_version"]
    with pytest.raises(VehicleProfileError, match='missing "schema_version"'):
        VehicleProfile.load(write_json(tmp_path, data))


def test_unsupported_schema_version_is_checked_first(tmp_path: Path):
    """A newer file version gets the version error even if other keys are unknown."""
    data = fake_profile_data()
    data["schema_version"] = 2
    data["zones"] = {}
    with pytest.raises(VehicleProfileError, match="Unsupported schema_version 2"):
        VehicleProfile.load(write_json(tmp_path, data))


def test_unknown_key(tmp_path: Path):
    """A typo such as "lenght_m" is refused, with the key named."""
    data = fake_profile_data()
    data["lenght_m"] = 4.0
    with pytest.raises(VehicleProfileError, match="lenght_m"):
        VehicleProfile.load(write_json(tmp_path, data))


def test_missing_required_key(tmp_path: Path):
    """A missing wheelbase is refused, with the key named."""
    data = fake_profile_data()
    del data["wheelbase_m"]
    with pytest.raises(VehicleProfileError, match="missing key.*wheelbase_m"):
        VehicleProfile.load(write_json(tmp_path, data))


def test_bool_width_is_refused(tmp_path: Path):
    """`"width_m": true` must not pass as the number 1."""
    data = fake_profile_data()
    data["width_m"] = True
    with pytest.raises(VehicleProfileError, match='"width_m" must be a number'):
        VehicleProfile.load(write_json(tmp_path, data))


def test_parts_not_adding_up_to_length(tmp_path: Path):
    """Overhangs + wheelbase must equal the length (here 0.9 short)."""
    data = fake_profile_data()
    data["rear_overhang_m"] = 0.1
    with pytest.raises(VehicleProfileError, match="must equal length_m"):
        VehicleProfile.load(write_json(tmp_path, data))


def test_save_refuses_invalid_profile(tmp_path: Path):
    """A broken profile never reaches the disk."""
    profile = VehicleProfile.from_dict(fake_profile_data())
    profile.width_m = -1.0
    path = tmp_path / "out.json"
    with pytest.raises(VehicleProfileError, match='"width_m"'):
        profile.save(path)
    assert not path.exists()


def test_empty_name_is_refused():
    """validate() refuses an empty name."""
    data = fake_profile_data()
    data["name"] = ""
    with pytest.raises(VehicleProfileError, match='"name"'):
        VehicleProfile.from_dict(data).validate()


def test_footprint_corners_are_centred_on_origin():
    """A 4.0 x 1.8 car has corners at +-0.9 (x) and +-2.0 (y), front-left first."""
    profile = VehicleProfile.from_dict(fake_profile_data())
    assert profile.footprint_corners_m() == [(-0.9, 2.0), (0.9, 2.0), (0.9, -2.0), (-0.9, -2.0)]


def test_axle_positions_with_unequal_overhangs():
    """Front 1.2, wheelbase 2.0, rear 0.8 (length 4.0): axles at y = +0.8 and -1.2."""
    data = fake_profile_data()
    data["front_overhang_m"] = 1.2
    data["rear_overhang_m"] = 0.8
    profile = VehicleProfile.from_dict(data)
    assert profile.front_axle_y_m() == pytest.approx(0.8)
    assert profile.rear_axle_y_m() == pytest.approx(-1.2)
    # The axles are exactly one wheelbase apart.
    assert profile.front_axle_y_m() - profile.rear_axle_y_m() == pytest.approx(2.0)


def test_shipped_example_profiles_load():
    """Every profile in configs/vehicles/ is valid (catches a broken file before a run)."""
    folder = Path(__file__).resolve().parents[2] / "configs" / "vehicles"
    paths = sorted(folder.glob("*.json"))
    assert paths, "configs/vehicles/ should hold at least one example profile"
    for path in paths:
        VehicleProfile.load(path)


def test_file_without_zones_uses_the_defaults(tmp_path: Path):
    """A pre-D3 file (no "zones") loads, gets the 0.5 / 1.5 m defaults, and saves unchanged."""
    path = write_json(tmp_path, fake_profile_data())
    profile = VehicleProfile.load(path)
    assert profile.zones is None
    assert profile.zone_distances() == ZoneDistances(red_m=0.5, yellow_m=1.5)
    assert "zones" not in profile.to_dict()


def test_file_with_zones_block(tmp_path: Path):
    """A "zones" block is read, used, and written back by save()."""
    data = fake_profile_data()
    data["zones"] = {"red_m": 0.8, "yellow_m": 2.0}
    profile = VehicleProfile.load(write_json(tmp_path, data))
    assert profile.zone_distances() == ZoneDistances(red_m=0.8, yellow_m=2.0)
    out = tmp_path / "out.json"
    profile.save(out)
    assert json.loads(out.read_text(encoding="utf-8"))["zones"] == {"red_m": 0.8, "yellow_m": 2.0}
    assert VehicleProfile.load(out) == profile


@pytest.mark.parametrize(
    "zones, message",
    [
        ({"red_m": 1.5, "yellow_m": 0.5}, "smaller than"),
        ({"red_m": -1.0, "yellow_m": 1.5}, "positive finite"),
        ({"red_m": 0.5, "yellow_m": 1.5, "blue_m": 9}, "Unknown key"),
        ({"red_m": 0.5}, "missing"),
        (None, "must be an object"),
    ],
)
def test_bad_zones_block_is_refused(tmp_path: Path, zones, message):
    """Swapped, negative, unknown-key, half-filled and null zones blocks give a clear error."""
    data = fake_profile_data()
    data["zones"] = zones
    with pytest.raises(VehicleProfileError, match=message):
        VehicleProfile.load(write_json(tmp_path, data))


def test_shipped_data1_profile_has_default_zones():
    """configs/vehicles/avm_slam_data1.json (written before D3) still loads, with defaults."""
    path = Path(__file__).resolve().parents[2] / "configs" / "vehicles" / "avm_slam_data1.json"
    profile = VehicleProfile.load(path)
    assert profile.zones is None
    assert profile.zone_distances() == ZoneDistances()


def test_zones_of_the_wrong_type_give_a_clear_error():
    """A dict passed as zones (instead of ZoneDistances) gives VehicleProfileError."""
    data = fake_profile_data()
    profile = VehicleProfile.from_dict(data)
    profile.zones = {"red_m": 0.5, "yellow_m": 1.5}
    with pytest.raises(VehicleProfileError, match="ZoneDistances"):
        profile.validate()
