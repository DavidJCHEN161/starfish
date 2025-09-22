#!/usr/bin/env python3
"""Pipeline for round/channel-organized 2D imaging experiments.

This script builds an automated workflow tailored for experiments stored as
``round{n}/ch{m}.tif`` tiles.  It loads all rounds/channels into an
:class:`starfish.ImageStack`, performs optional registration using the DAPI
channel, applies a configurable preprocessing chain, runs spot detection, and
exports both the detected spot table and intensities for downstream analysis.

Running from PyCharm or other IDEs
----------------------------------

When the script is launched without command-line arguments it will look for a
JSON configuration file named :file:`round_based_pipeline_config.json` in the
same directory.  The configuration exposes the same parameters as the command
line interface and allows Windows users to run the pipeline directly from an
IDE without crafting command strings.  The repository ships with
``round_based_pipeline_config.example.json`` – copy it next to this script,
adjust the paths and options, and the pipeline will run with those settings.

The original CLI remains available for automation or headless usage.  See
``python workflows/round_based_pipeline.py --help`` for all available options.

Handling mismatched tile dimensions
-----------------------------------

Some acquisition systems emit rounds whose TIFF tiles differ by a few pixels
in width or height.  Set ``tile_size_mode`` to ``"crop"`` in the configuration
to automatically center-crop every tile down to the smallest common field of
view so that the stack loads without errors.  The default ``"strict"`` mode
keeps the previous behavior and raises if any mismatch is detected.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, List, Mapping, Tuple

import numpy as np
import tifffile

from numpy.typing import NDArray

from starfish import ImageStack
from starfish.core.image import ApplyTransform, Filter, LearnTransform
from starfish.core.intensity_table.intensity_table import IntensityTable
from starfish.core.intensity_table.intensity_table_coordinates import (
    transfer_physical_coords_to_intensity_table,
)
from starfish.core.spots.DecodeSpots.trace_builders import TRACE_BUILDERS
from starfish.core.types import Axes, Levels, SpotFindingResults, TraceBuildingStrategies
from starfish.image import LearnTransform as LearnTransformModule
from starfish.spots import FindSpots


CONFIG_FILENAME = "round_based_pipeline_config.json"
CONFIG_EXAMPLE_FILENAME = "round_based_pipeline_config.example.json"


def normalize_tile_size_mode(value: str) -> str:
    mode = value.lower()
    if mode not in {"strict", "crop"}:
        raise ValueError(
            "tile_size_mode must be either 'strict' (require identical XY dimensions) "
            "or 'crop' (center-crop larger tiles down to the common minimum size)."
        )
    return mode


@dataclass(frozen=True)
class PipelineConfig:
    """Parameter bundle used to drive :func:`run_pipeline`."""

    input_root: Path
    output_root: Path
    tile_size_mode: str = "strict"
    register: bool = False
    dapi_channel: int = 3
    reference_round: int = 0
    upsampling: int = 100
    normalization: str | None = "none"
    masking_radius: int = 8
    gaussian_sigma: float = 1.0
    clip_p_min: float = 0.0
    clip_p_max: float = 99.9
    min_distance: int = 3
    stringency: int = 0
    min_obj_area: int = 2
    max_obj_area: int = 120
    threshold: float | None = None
    spot_reference_round: int | None = None
    spot_reference_channel: int | None = None
    verbose: bool = True

    @property
    def normalization_value(self) -> str | None:
        if self.normalization is None:
            return None
        value = self.normalization.lower()
        return None if value == "none" else value

    @staticmethod
    def _coerce_optional_int(value: Any) -> int | None:
        if value is None or value == "":
            return None
        return int(value)

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> "PipelineConfig":
        """Instantiate from a dictionary (e.g. parsed JSON)."""

        return cls(
            input_root=Path(mapping["input_root"]).expanduser(),
            output_root=Path(mapping["output_root"]).expanduser(),
            register=bool(mapping.get("register", False)),
            tile_size_mode=normalize_tile_size_mode(str(mapping.get("tile_size_mode", "strict"))),
            dapi_channel=int(mapping.get("dapi_channel", 3)),
            reference_round=int(mapping.get("reference_round", 0)),
            upsampling=int(mapping.get("upsampling", 100)),
            normalization=mapping.get("normalization", "none"),
            masking_radius=int(mapping.get("masking_radius", 8)),
            gaussian_sigma=float(mapping.get("gaussian_sigma", 1.0)),
            clip_p_min=float(mapping.get("clip_p_min", 0.0)),
            clip_p_max=float(mapping.get("clip_p_max", 99.9)),
            min_distance=int(mapping.get("min_distance", 3)),
            stringency=int(mapping.get("stringency", 0)),
            min_obj_area=int(mapping.get("min_obj_area", 2)),
            max_obj_area=int(mapping.get("max_obj_area", 120)),
            threshold=(
                None
                if mapping.get("threshold") in {None, ""}
                else float(mapping["threshold"])
            ),
            spot_reference_round=cls._coerce_optional_int(mapping.get("spot_reference_round")),
            spot_reference_channel=cls._coerce_optional_int(mapping.get("spot_reference_channel")),
            verbose=bool(mapping.get("verbose", True)),
        )

    @classmethod
    def from_args(cls, args: argparse.Namespace) -> "PipelineConfig":
        return cls(
            input_root=args.input_root,
            output_root=args.output_root,
            register=args.register,
            tile_size_mode=normalize_tile_size_mode(args.tile_size_mode),
            dapi_channel=args.dapi_channel,
            reference_round=args.reference_round,
            upsampling=args.upsampling,
            normalization=args.normalization,
            masking_radius=args.masking_radius,
            gaussian_sigma=args.gaussian_sigma,
            clip_p_min=args.clip_p_min,
            clip_p_max=args.clip_p_max,
            min_distance=args.min_distance,
            stringency=args.stringency,
            min_obj_area=args.min_obj_area,
            max_obj_area=args.max_obj_area,
            threshold=args.threshold,
            spot_reference_round=args.spot_reference_round,
            spot_reference_channel=args.spot_reference_channel,
            verbose=not args.no_verbose,
        )


@dataclass(frozen=True)
class AcquisitionSummary:
    """Simple structured summary of the loaded experiment."""

    rounds: int
    channels: int
    height: int
    width: int
    dtype: str


def natural_key(text: str) -> List[object]:
    """Key function for natural sorting of strings containing integers."""

    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", text)]


def list_round_directories(root: Path) -> List[Path]:
    candidates = [p for p in root.iterdir() if p.is_dir()]
    rounds = sorted(candidates, key=lambda p: natural_key(p.name))
    if not rounds:
        raise ValueError(f"No round directories were found under {root}.")
    return rounds


def list_channel_files(round_dir: Path) -> List[Path]:
    candidates = sorted(round_dir.glob("*.tif*"), key=lambda p: natural_key(p.name))
    if not candidates:
        raise ValueError(f"No TIFF channels were found in {round_dir}.")
    return candidates


def center_crop(tile: np.ndarray, target_y: int, target_x: int) -> np.ndarray:
    """Crop ``tile`` around its center so it matches ``target_y``/``target_x``."""

    current_y, current_x = tile.shape[-2:]
    if current_y == target_y and current_x == target_x:
        return tile
    if current_y < target_y or current_x < target_x:
        raise ValueError(
            "Cannot crop tile because it is smaller than the requested dimensions: "
            f"tile size {(current_y, current_x)}, target {(target_y, target_x)}."
        )

    start_y = (current_y - target_y) // 2
    start_x = (current_x - target_x) // 2
    end_y = start_y + target_y
    end_x = start_x + target_x
    return tile[..., start_y:end_y, start_x:end_x]


def normalize_to_float32(tile: NDArray[np.generic]) -> NDArray[np.float32]:
    """Convert ``tile`` to ``float32`` within the ``[0, 1]`` range."""

    if tile.dtype == np.float32:
        min_val = float(tile.min(initial=0.0))
        max_val = float(tile.max(initial=0.0))
        if 0.0 <= min_val and max_val <= 1.0:
            return tile

    if np.issubdtype(tile.dtype, np.integer):
        info = np.iinfo(tile.dtype)
        tile32 = tile.astype(np.float32)
        tile32 -= info.min
        denom = info.max - info.min
        if denom > 0:
            tile32 /= denom
        np.clip(tile32, 0.0, 1.0, out=tile32)
        return tile32

    if np.issubdtype(tile.dtype, np.floating):
        tile32 = tile.astype(np.float32, copy=False)
        min_val = float(tile32.min(initial=0.0))
        max_val = float(tile32.max(initial=0.0))
        if min_val < 0.0:
            tile32 = tile32 - min_val
            max_val = float(tile32.max(initial=0.0))
        if max_val > 1.0 and max_val != 0.0:
            tile32 = tile32 / max_val
        np.clip(tile32, 0.0, 1.0, out=tile32)
        return tile32.astype(np.float32, copy=False)

    raise TypeError(
        "Unsupported tile dtype. Expected integer or floating-point array, "
        f"received {tile.dtype}."
    )


def load_round_channel_stack(root: Path, tile_size_mode: str = "strict") -> Tuple[ImageStack, AcquisitionSummary]:
    """Load ``round*/ch*.tif`` data into an ImageStack."""

    round_dirs = list_round_directories(root)
    channel_files = list_channel_files(round_dirs[0])

    # Inspect all tiles to determine common dimensions and validate shapes.
    first_tile = tifffile.imread(str(channel_files[0]))
    if first_tile.ndim not in {2, 3}:
        raise ValueError(
            "Only 2D or 3D TIFF stacks are supported. "
            f"Received an array with {first_tile.ndim} dimensions."
        )
    zplanes = 1 if first_tile.ndim == 2 else first_tile.shape[0]
    min_y = max_y = first_tile.shape[-2]
    min_x = max_x = first_tile.shape[-1]

    for round_dir in round_dirs:
        channels = list_channel_files(round_dir)
        if len(channels) != len(channel_files):
            raise ValueError(
                "Inconsistent number of channels. "
                f"Expected {len(channel_files)}, found {len(channels)} in {round_dir}."
            )
        for channel_path in channels:
            with tifffile.TiffFile(str(channel_path)) as tif:
                tile_shape = tif.series[0].shape
            if len(tile_shape) not in {2, 3}:
                raise ValueError(
                    "Only 2D or 3D TIFF stacks are supported. "
                    f"Received an array with {len(tile_shape)} dimensions in {channel_path}."
                )
            tile_z = 1 if len(tile_shape) == 2 else tile_shape[0]
            if tile_z != zplanes:
                raise ValueError(
                    "Tile dimensionality mismatch. "
                    f"Expected {zplanes} z-planes, found {tile_z} in {channel_path}."
                )
            tile_y, tile_x = tile_shape[-2:]
            min_y = min(min_y, tile_y)
            max_y = max(max_y, tile_y)
            min_x = min(min_x, tile_x)
            max_x = max(max_x, tile_x)

    requires_uniform_size = max_y == min_y and max_x == min_x
    if tile_size_mode == "strict" and not requires_uniform_size:
        raise ValueError(
            "All tiles must have identical XY dimensions. "
            f"Observed size range y={min_y}-{max_y}, x={min_x}-{max_x}. "
            "Set tile_size_mode='crop' in the configuration to center-crop larger tiles."
        )

    target_y = min_y if tile_size_mode == "crop" else max_y
    target_x = min_x if tile_size_mode == "crop" else max_x

    if tile_size_mode == "crop" and not requires_uniform_size:
        print(
            "[round_based_pipeline] Cropping tiles with larger XY dimensions "
            f"down to {target_y}×{target_x} pixels.",
            file=sys.stderr,
        )

    array = np.zeros(
        (len(round_dirs), len(channel_files), zplanes, target_y, target_x), dtype=np.float32
    )

    for r_index, round_dir in enumerate(round_dirs):
        channels = list_channel_files(round_dir)
        for c_index, channel_path in enumerate(channels):
            tile = tifffile.imread(str(channel_path))
            if tile.ndim == 2 and zplanes == 1:
                tile_data = normalize_to_float32(tile)
                if tile_size_mode == "crop":
                    tile_data = center_crop(tile_data, target_y, target_x)
                if tile_data.shape != (target_y, target_x):
                    raise ValueError(
                        "Tile XY dimensions do not match the reference size. "
                        f"Expected {(target_y, target_x)}, found {tile_data.shape} in {channel_path}."
                    )
                array[r_index, c_index, 0] = tile_data
            elif tile.ndim == 3 and tile.shape[0] == zplanes:
                tile_data = normalize_to_float32(tile)
                if tile_size_mode == "crop":
                    tile_data = center_crop(tile_data, target_y, target_x)
                if tile_data.shape[-2:] != (target_y, target_x):
                    raise ValueError(
                        "Tile XY dimensions do not match the reference size. "
                        f"Expected {(target_y, target_x)}, found {tile_data.shape[-2:]} in {channel_path}."
                    )
                array[r_index, c_index] = tile_data
            else:
                raise ValueError(
                    f"Tile dimensionality mismatch in {channel_path}: expected {zplanes} z-planes."
                )

    stack = ImageStack.from_numpy(array)
    summary = AcquisitionSummary(
        rounds=array.shape[0],
        channels=array.shape[1],
        height=target_y,
        width=target_x,
        dtype=str(array.dtype),
    )
    return stack, summary


def learn_round_transforms(
    dapi_stack: ImageStack,
    reference_round: int,
    upsampling: int,
    normalization: str | None,
    verbose: bool,
) -> LearnTransformModule.transforms_list.TransformsList:
    reference = dapi_stack.sel({Axes.ROUND: reference_round})
    learner = LearnTransform.Translation(
        reference_stack=reference, axes=Axes.ROUND, upsampling=upsampling, normalization=normalization
    )
    return learner.run(dapi_stack, verbose=verbose)


def apply_registration(
    stack: ImageStack,
    transforms_list: LearnTransformModule.transforms_list.TransformsList,
    verbose: bool,
) -> ImageStack:
    warp = ApplyTransform.Warp()
    return warp.run(stack, transforms_list=transforms_list, in_place=False, verbose=verbose)


def preprocess_stack(
    stack: ImageStack,
    masking_radius: int,
    gaussian_sigma: float,
    clip_p_min: float,
    clip_p_max: float,
    verbose: bool,
) -> ImageStack:
    """Apply a default preprocessing sequence: white top-hat, Gaussian blur, percentile clip."""

    is_volume = stack.num_zplanes > 1
    wth = Filter.WhiteTophat(masking_radius=masking_radius, is_volume=is_volume)
    stack = wth.run(stack, in_place=False, verbose=verbose)

    gaussian = Filter.GaussianLowPass(sigma=gaussian_sigma, is_volume=is_volume)
    stack = gaussian.run(stack, in_place=False, verbose=verbose)

    clip = Filter.Clip(
        p_min=clip_p_min,
        p_max=clip_p_max,
        is_volume=is_volume,
        level_method=Levels.SCALE_SATURATED_BY_CHUNK,
    )
    stack = clip.run(stack, in_place=False, verbose=verbose)

    return stack


def detect_spots(
    stack: ImageStack,
    min_distance: int,
    stringency: int,
    min_obj_area: int,
    max_obj_area: int,
    threshold: float | None,
    reference_round: int | None,
    reference_channel: int | None,
    is_volume: bool,
    verbose: bool,
) -> SpotFindingResults:
    finder = FindSpots.LocalMaxPeakFinder(
        min_distance=min_distance,
        stringency=stringency,
        min_obj_area=min_obj_area,
        max_obj_area=max_obj_area,
        threshold=threshold,
        is_volume=is_volume,
        verbose=verbose,
    )

    reference_image = None
    if reference_round is not None and reference_channel is not None:
        reference_image = stack.sel({Axes.ROUND: reference_round, Axes.CH: reference_channel})
    return finder.run(stack, reference_image=reference_image)


def build_intensity_table(spots: SpotFindingResults) -> IntensityTable:
    builder = TRACE_BUILDERS[TraceBuildingStrategies.EXACT_MATCH]
    intensities = builder(spot_results=spots)
    transfer_physical_coords_to_intensity_table(intensity_table=intensities, spots=spots)
    return intensities


def save_pipeline_outputs(
    *,
    output_root: Path,
    summary: AcquisitionSummary,
    registered: ImageStack | None,
    filtered: ImageStack,
    spots: SpotFindingResults,
    intensities: IntensityTable,
    transforms_list: LearnTransformModule.transforms_list.TransformsList | None,
) -> None:
    output_root.mkdir(parents=True, exist_ok=True)

    (output_root / "summary.json").write_text(json.dumps(asdict(summary), indent=2))

    if transforms_list is not None:
        transforms_path = output_root / "transforms_list.json"
        transforms_list.to_json(str(transforms_path))

    if registered is not None:
        registered.xarray.to_dataset(name="registered").to_netcdf(output_root / "registered_stack.nc")

    filtered.xarray.to_dataset(name="filtered").to_netcdf(output_root / "filtered_stack.nc")

    spots.save(str(output_root / "spot_results"))

    intensities.to_netcdf(output_root / "spot_intensities.nc")
    intensities.to_features_dataframe().to_csv(output_root / "spot_intensities.csv", index=False)

    with (output_root / "counts.txt").open("w", encoding="utf-8") as fh:
        fh.write(f"total_spots\t{spots.count_total_spots()}\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, required=True, help="Root folder containing round directories.")
    parser.add_argument("--output-root", type=Path, required=True, help="Directory where outputs will be written.")
    parser.add_argument(
        "--tile-size-mode",
        choices=("strict", "crop"),
        default="strict",
        help=(
            "How to handle tiles with mismatched XY dimensions: 'strict' raises an error, "
            "'crop' center-crops larger tiles down to the smallest common size."
        ),
    )
    parser.add_argument("--register", action="store_true", help="Enable translational registration using the DAPI channel.")
    parser.add_argument("--dapi-channel", type=int, default=3, help="Channel index containing DAPI for registration.")
    parser.add_argument("--reference-round", type=int, default=0, help="Round index to use as registration reference.")
    parser.add_argument("--upsampling", type=int, default=100, help="Phase cross correlation upsampling factor.")
    parser.add_argument(
        "--normalization",
        choices=("phase", "none"),
        default="none",
        help="Phase correlation normalization strategy when learning transforms.",
    )
    parser.add_argument("--masking-radius", type=int, default=8, help="Radius for white top-hat filtering (pixels).")
    parser.add_argument("--gaussian-sigma", type=float, default=1.0, help="Sigma for Gaussian low-pass filter.")
    parser.add_argument("--clip-p-min", type=float, default=0.0, help="Lower percentile for intensity clipping.")
    parser.add_argument("--clip-p-max", type=float, default=99.9, help="Upper percentile for intensity clipping.")
    parser.add_argument("--min-distance", type=int, default=3, help="Minimum pixel distance between peaks.")
    parser.add_argument("--stringency", type=int, default=0, help="Stringency offset when auto-selecting thresholds.")
    parser.add_argument("--min-obj-area", type=int, default=2, help="Smallest spot area accepted (pixels).")
    parser.add_argument("--max-obj-area", type=int, default=120, help="Largest spot area accepted (pixels).")
    parser.add_argument("--threshold", type=float, default=None, help="Optional absolute intensity threshold.")
    parser.add_argument(
        "--spot-reference-round",
        type=int,
        default=None,
        help="Round index used to seed spot detection (optional).",
    )
    parser.add_argument(
        "--spot-reference-channel",
        type=int,
        default=None,
        help="Channel index used to seed spot detection (optional).",
    )
    parser.add_argument("--no-verbose", action="store_true", help="Disable verbose progress messages.")
    return parser.parse_args()


def run_pipeline(config: PipelineConfig) -> None:
    stack, summary = load_round_channel_stack(config.input_root, config.tile_size_mode)

    transforms_list = None
    registered = None
    working_stack = stack

    if config.register:
        dapi_stack = stack.sel({Axes.CH: config.dapi_channel})
        transforms_list = learn_round_transforms(
            dapi_stack=dapi_stack,
            reference_round=config.reference_round,
            upsampling=config.upsampling,
            normalization=config.normalization_value,
            verbose=config.verbose,
        )
        registered = apply_registration(stack, transforms_list, verbose=config.verbose)
        working_stack = registered

    filtered = preprocess_stack(
        working_stack,
        masking_radius=config.masking_radius,
        gaussian_sigma=config.gaussian_sigma,
        clip_p_min=config.clip_p_min,
        clip_p_max=config.clip_p_max,
        verbose=config.verbose,
    )

    spots = detect_spots(
        filtered,
        min_distance=config.min_distance,
        stringency=config.stringency,
        min_obj_area=config.min_obj_area,
        max_obj_area=config.max_obj_area,
        threshold=config.threshold,
        reference_round=config.spot_reference_round,
        reference_channel=config.spot_reference_channel,
        is_volume=filtered.num_zplanes > 1,
        verbose=config.verbose,
    )

    intensities = build_intensity_table(spots)

    save_pipeline_outputs(
        output_root=config.output_root,
        summary=summary,
        registered=registered,
        filtered=filtered,
        spots=spots,
        intensities=intensities,
        transforms_list=transforms_list,
    )


def load_pipeline_config(config_path: Path | None = None) -> PipelineConfig:
    if config_path is None:
        config_path = Path(__file__).with_name(CONFIG_FILENAME)

    if not config_path.exists():
        example_path = Path(__file__).with_name(CONFIG_EXAMPLE_FILENAME)
        raise FileNotFoundError(
            "No pipeline configuration file was found. "
            f"Create {config_path.name} based on {example_path.name} and rerun the script."
        )

    with config_path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    return PipelineConfig.from_mapping(data)


def main(config: PipelineConfig | None = None) -> None:
    if config is None:
        config = load_pipeline_config()
    run_pipeline(config)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        parsed_args = parse_args()
        main(PipelineConfig.from_args(parsed_args))
    else:
        main()
