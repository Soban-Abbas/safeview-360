"""Tests for io/image_sequence.py, using tiny fake images (never the real dataset)."""

import json
import logging
from pathlib import Path

import cv2
import numpy as np
import pytest

from safeview360.core.types import CameraId
from safeview360.io.image_sequence import ImageSequenceSource, index_camera_folders
from safeview360.io.image_sequence_config import ImageSequenceConfig

# Tiny fake image size: width 6, height 4 pixels.
WIDTH = 6
HEIGHT = 4

MAPPING = {"Cam0": CameraId.LEFT, "Cam1": CameraId.FRONT}


def _write_image(root: Path, folder: str, name: str, value: int, ext: str = ".png") -> None:
    """Write one fake image where every pixel equals `value` (lets tests tell images apart)."""
    image_folder = root / folder / "Data" / "Image"
    image_folder.mkdir(parents=True, exist_ok=True)
    image = np.full((HEIGHT, WIDTH, 3), value, dtype=np.uint8)
    assert cv2.imwrite(str(image_folder / f"{name}{ext}"), image)


def _make_dataset(root: Path, names: list) -> None:
    """Two cameras with the same names. Pixel value: Cam0 = 10 + i, Cam1 = 100 + i."""
    for i, name in enumerate(names):
        _write_image(root, "Cam0", name, 10 + i)
        _write_image(root, "Cam1", name, 100 + i)


def test_frames_come_in_number_order_with_the_configured_mapping(tmp_path):
    """FrameSets are sorted by file number and each folder lands on its mapped camera."""
    _make_dataset(tmp_path, ["20", "9", "100"])  # written out of order on purpose
    source = ImageSequenceSource(tmp_path, ImageSequenceConfig(camera_folders=MAPPING))

    frame_sets = list(source.frames())

    assert [fs.timestamp_ns for fs in frame_sets] == [9, 20, 100]
    first = frame_sets[0]
    assert set(first.frames) == {CameraId.LEFT, CameraId.FRONT}
    # "9" was written second (i = 1): Cam0 -> LEFT = 11, Cam1 -> FRONT = 101.
    assert first.frames[CameraId.LEFT][0, 0, 0] == 11
    assert first.frames[CameraId.FRONT][0, 0, 0] == 101
    assert first.frames[CameraId.LEFT].shape == (HEIGHT, WIDTH, 3)


def test_camera_ids_frame_size_and_length(tmp_path):
    """camera_ids follow the config order; frame_size is (width, height)."""
    _make_dataset(tmp_path, ["1", "2"])
    source = ImageSequenceSource(tmp_path, ImageSequenceConfig(camera_folders=MAPPING))
    assert source.camera_ids == [CameraId.LEFT, CameraId.FRONT]
    assert source.frame_size == (WIDTH, HEIGHT)
    assert len(source) == 2


def test_jpg_images_are_read(tmp_path):
    """The real dataset uses .jpg, so .jpg must work as well as .png."""
    _write_image(tmp_path, "Cam0", "5", 50, ext=".jpg")
    _write_image(tmp_path, "Cam1", "5", 60, ext=".jpg")
    source = ImageSequenceSource(tmp_path, ImageSequenceConfig(camera_folders=MAPPING))
    frame_set = next(source.frames())
    # JPG is lossy, so allow a small difference on a flat image.
    assert abs(int(frame_set.frames[CameraId.LEFT][0, 0, 0]) - 50) <= 2


def test_name_to_ns_factor_is_applied(tmp_path):
    """timestamp_ns = file number * name_to_ns_factor."""
    _make_dataset(tmp_path, ["7"])
    config = ImageSequenceConfig(camera_folders=MAPPING, name_to_ns_factor=1000)
    source = ImageSequenceSource(tmp_path, config)
    assert next(source.frames()).timestamp_ns == 7000


def test_missing_names_are_reported_and_skipped(tmp_path, caplog):
    """A name that one camera lacks is skipped, logged and listed in missing_names."""
    _make_dataset(tmp_path, ["1", "3"])
    _write_image(tmp_path, "Cam0", "2", 0)  # only in Cam0

    with caplog.at_level(logging.WARNING):
        source = ImageSequenceSource(tmp_path, ImageSequenceConfig(camera_folders=MAPPING))

    assert [fs.timestamp_ns for fs in source.frames()] == [1, 3]
    assert source.missing_names == {"2": [CameraId.FRONT]}
    assert "missing" in caplog.text


def test_no_common_name_is_an_error(tmp_path):
    """If no name exists in every camera, there is nothing to show: fail clearly."""
    _write_image(tmp_path, "Cam0", "1", 0)
    _write_image(tmp_path, "Cam1", "2", 0)
    with pytest.raises(ValueError, match="No file name"):
        ImageSequenceSource(tmp_path, ImageSequenceConfig(camera_folders=MAPPING))


def test_images_are_read_one_frame_set_at_a_time(tmp_path):
    """A broken later image only fails when reached: proves frames are not all preloaded."""
    _make_dataset(tmp_path, ["1", "2"])
    (tmp_path / "Cam0" / "Data" / "Image" / "2.png").write_bytes(b"not an image")
    source = ImageSequenceSource(tmp_path, ImageSequenceConfig(camera_folders=MAPPING))

    frames = source.frames()
    assert next(frames).timestamp_ns == 1
    with pytest.raises(IOError, match="Could not read image"):
        next(frames)


def test_from_config_file(tmp_path):
    """The mapping can come from a JSON config file."""
    _make_dataset(tmp_path, ["1"])
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({"camera_folders": {"Cam0": "back", "Cam1": "right"}}))
    source = ImageSequenceSource.from_config_file(tmp_path, config_path)
    assert source.camera_ids == [CameraId.BACK, CameraId.RIGHT]


def test_index_camera_folders_uses_names_only(tmp_path):
    """Empty placeholder files are enough: the index never opens an image."""
    for folder, names in {"Cam0": ["1", "2"], "Cam1": ["2", "3"]}.items():
        image_folder = tmp_path / folder / "Data" / "Image"
        image_folder.mkdir(parents=True)
        for name in names:
            (image_folder / f"{name}.jpg").write_bytes(b"")

    index = index_camera_folders(tmp_path, ImageSequenceConfig(camera_folders=MAPPING))

    assert index.names == ["2"]
    assert index.missing == {"1": [CameraId.FRONT], "3": [CameraId.LEFT]}


def test_frame_set_at_reads_any_position_and_rejects_bad_index(tmp_path):
    """frame_set_at(i) gives the same FrameSet as the i-th item of frames()."""
    _make_dataset(tmp_path, ["5", "6", "7"])
    source = ImageSequenceSource(tmp_path, ImageSequenceConfig(camera_folders=MAPPING))

    last = source.frame_set_at(2)
    first = source.frame_set_at(0)

    assert last.timestamp_ns == 7
    assert last.frames[CameraId.FRONT][0, 0, 0] == 102
    assert first.timestamp_ns == 5
    for i, from_iterator in enumerate(source.frames()):
        from_index = source.frame_set_at(i)
        assert from_index.timestamp_ns == from_iterator.timestamp_ns
        for camera in from_iterator.frames:
            assert np.array_equal(from_index.frames[camera], from_iterator.frames[camera])
    with pytest.raises(IndexError):
        source.frame_set_at(3)
    with pytest.raises(IndexError):
        source.frame_set_at(-1)


def test_timestamp_at_uses_the_file_name_and_rejects_bad_index(tmp_path):
    """timestamp_at(i) gives the i-th file number times the factor, without reading images."""
    _make_dataset(tmp_path, ["5", "6", "7"])
    config = ImageSequenceConfig(camera_folders=MAPPING, name_to_ns_factor=1000)
    source = ImageSequenceSource(tmp_path, config)

    assert source.timestamp_at(0) == 5000
    assert source.timestamp_at(2) == 7000
    with pytest.raises(IndexError):
        source.timestamp_at(3)
