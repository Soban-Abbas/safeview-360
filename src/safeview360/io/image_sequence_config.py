"""Settings for ImageSequenceSource, read from a JSON config.

Which folder is which camera (FRONT, LEFT, ...) is a setting, never hard-coded, so the same
code works for any dataset or car. Example config: configs/avm_slam_data1.json.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Tuple

from safeview360.core.types import CameraId

# Defaults match the AVM-SLAM folder layout: <root>/Camera0/Data/Image/<number>.jpg
DEFAULT_IMAGE_SUBFOLDER = "Data/Image"
DEFAULT_IMAGE_EXTENSIONS = (".jpg", ".png")
# Default: the file-name number is used as timestamp_ns without any change.
# The real unit of the number is NOT verified (see ImageSequenceConfig).
DEFAULT_NAME_TO_NS_FACTOR = 1


@dataclass(frozen=True)
class ImageSequenceConfig:
    """Settings for reading 4 camera image folders.

    - camera_folders: folder name -> camera position, for example {"Camera1": CameraId.FRONT}.
    - image_subfolder: path inside each camera folder where the images are.
    - image_extensions: file endings that count as images (lower case, with the dot).
    - name_to_ns_factor: timestamp_ns = int(file name number) * name_to_ns_factor.
      The default 1 uses the number as it is. WARNING: the unit of the file-name number
      is UNVERIFIED. Do not trust timestamp_ns as real time until someone confirms the unit.

    Why this exists: keeps every dataset detail in a config file instead of in the code.
    """

    camera_folders: Dict[str, CameraId]
    image_subfolder: str = DEFAULT_IMAGE_SUBFOLDER
    image_extensions: Tuple[str, ...] = DEFAULT_IMAGE_EXTENSIONS
    name_to_ns_factor: int = DEFAULT_NAME_TO_NS_FACTOR


def parse_image_sequence_config(data: Dict[str, Any]) -> ImageSequenceConfig:
    """Turn a config dictionary (from load_json_config) into an ImageSequenceConfig.

    Inputs:
    - data: dict with key "camera_folders" (required) and optional keys
      "image_subfolder", "image_extensions", "name_to_ns_factor".

    Output:
    - ImageSequenceConfig

    Why this exists: checks the config early and gives a clear error message,
    instead of failing later in the middle of reading frames.
    """

    if "camera_folders" not in data:
        raise ValueError('Config is missing the key "camera_folders"')

    raw_folders = data["camera_folders"]
    if not isinstance(raw_folders, dict) or len(raw_folders) == 0:
        raise ValueError('"camera_folders" must be a non-empty object: folder name -> camera')

    camera_folders: Dict[str, CameraId] = {}
    for folder_name, camera_name in raw_folders.items():
        try:
            camera_id = CameraId(camera_name)
        except ValueError as e:
            allowed = [c.value for c in CameraId]
            raise ValueError(
                f'Unknown camera "{camera_name}" for folder "{folder_name}". Allowed: {allowed}'
            ) from e
        if camera_id in camera_folders.values():
            raise ValueError(f'Camera "{camera_name}" is used for more than one folder')
        camera_folders[folder_name] = camera_id

    raw_extensions = data.get("image_extensions", list(DEFAULT_IMAGE_EXTENSIONS))
    # Must be a list: a plain string like ".jpg" would be split into the letters ".", "j", ...
    if not isinstance(raw_extensions, list) or len(raw_extensions) == 0:
        raise ValueError(
            '"image_extensions" must be a non-empty list, for example [".jpg", ".png"]'
        )
    for ext in raw_extensions:
        if not isinstance(ext, str) or not ext.startswith("."):
            raise ValueError(
                'Every entry in "image_extensions" must start with a dot (like ".jpg"), '
                f"got: {ext!r}"
            )
    extensions = tuple(ext.lower() for ext in raw_extensions)

    factor = data.get("name_to_ns_factor", DEFAULT_NAME_TO_NS_FACTOR)
    # bool is a subclass of int in Python, so reject it explicitly.
    if not isinstance(factor, int) or isinstance(factor, bool) or factor <= 0:
        raise ValueError('"name_to_ns_factor" must be a positive whole number')

    return ImageSequenceConfig(
        camera_folders=camera_folders,
        image_subfolder=str(data.get("image_subfolder", DEFAULT_IMAGE_SUBFOLDER)),
        image_extensions=extensions,
        name_to_ns_factor=factor,
    )
