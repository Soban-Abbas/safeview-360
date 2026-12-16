"""Tests for io/image_sequence_config.py (parsing the ImageSequenceSource config)."""

import pytest

from safeview360.core.types import CameraId
from safeview360.io.image_sequence_config import parse_image_sequence_config


def test_minimal_config_uses_defaults():
    """Only camera_folders is required; the rest gets the documented defaults."""
    config = parse_image_sequence_config({"camera_folders": {"Cam0": "left", "Cam1": "front"}})
    assert config.camera_folders == {"Cam0": CameraId.LEFT, "Cam1": CameraId.FRONT}
    assert config.image_subfolder == "Data/Image"
    assert config.image_extensions == (".jpg", ".png")
    assert config.name_to_ns_factor == 1


def test_all_options_are_read():
    """Every optional key is read; extensions are made lower case."""
    config = parse_image_sequence_config(
        {
            "camera_folders": {"a": "back"},
            "image_subfolder": "imgs",
            "image_extensions": [".PNG"],
            "name_to_ns_factor": 1000,
        }
    )
    assert config.image_subfolder == "imgs"
    assert config.image_extensions == (".png",)
    assert config.name_to_ns_factor == 1000


def test_missing_camera_folders_is_an_error():
    """Without the mapping we cannot know which folder is which camera."""
    with pytest.raises(ValueError, match="camera_folders"):
        parse_image_sequence_config({})


def test_unknown_camera_name_is_an_error():
    """A typo like "frnt" must fail early with a clear message."""
    with pytest.raises(ValueError, match="frnt"):
        parse_image_sequence_config({"camera_folders": {"Cam0": "frnt"}})


def test_same_camera_twice_is_an_error():
    """Two folders cannot both be the FRONT camera."""
    with pytest.raises(ValueError, match="more than one"):
        parse_image_sequence_config({"camera_folders": {"a": "front", "b": "front"}})


@pytest.mark.parametrize("bad_factor", [0, -5, 1.5, True, "1"])
def test_bad_name_to_ns_factor_is_an_error(bad_factor):
    """The factor must be a positive whole number so timestamp_ns stays an int."""
    with pytest.raises(ValueError, match="name_to_ns_factor"):
        parse_image_sequence_config(
            {"camera_folders": {"a": "front"}, "name_to_ns_factor": bad_factor}
        )


@pytest.mark.parametrize("bad_extensions", [".jpg", [], {"a": ".jpg"}])
def test_image_extensions_must_be_a_non_empty_list(bad_extensions):
    """A plain string or an empty list is a config mistake, not a list of endings."""
    with pytest.raises(ValueError, match="must be a non-empty list"):
        parse_image_sequence_config(
            {"camera_folders": {"a": "front"}, "image_extensions": bad_extensions}
        )


@pytest.mark.parametrize("bad_entry", ["jpg", "", 5])
def test_every_image_extension_must_start_with_a_dot(bad_entry):
    """ "jpg" without the dot would never match a file ending, so it must fail clearly."""
    with pytest.raises(ValueError, match="must start with a dot"):
        parse_image_sequence_config(
            {"camera_folders": {"a": "front"}, "image_extensions": [".png", bad_entry]}
        )
