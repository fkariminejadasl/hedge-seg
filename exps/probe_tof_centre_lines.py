"""
Do the German TOF centre lines follow the hedges, or do they also draw lines
that are not hedge?

scripts/data/build_tof_germany_dataset.py shrinks the Linear polygons to
centre lines. The polygons were cut from a canopy height model, so they have
gaps where the canopy is open, and uneven edges. Around a gap the centre line
splits in two, a row of gaps gives a ladder with short lines across the
strip, and where the edge sticks out a short side branch grows. Nobody would
draw those, so they would count as missed hedge.

This converts the same 4 tiles (the 6th of each region, 64 crops) twice with
convert_tile: once with hole filling and the width-based branch cut turned off
(hole_px=0, width_factor=0, only the fixed 10 m cut), once with the values of
the build (hole_px=8000, 500 m2, and width_factor=2). It counts the label
pieces and their length. Pieces are at most 100 m (max_piece_px).

Result (2026-11-23, cluster):

    setting              pieces   under 20 m   length km
    fixed 10 m cut only     561          404       11.04
    as in the build         223           73        8.51

So 2.5 km of the 11.0 km, 23%, was false lines. In the two busiest
crops (NRW_N_32_460_5733_r2c0, SH_32_568_5968_r2c2) the pieces went from 58
and 55, with a median of 11 m, to 9 and 11, one line per tree strip. The
overlays were checked by eye.

Run on the cluster, about 3 minutes, one process (fits a login node):

    PYTHONPATH=. python exps/probe_tof_centre_lines.py
"""

import importlib.util
import sys
import tempfile
from pathlib import Path

import geopandas as gpd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hedge_seg.paths import DATA_ROOT  # noqa: E402

# scripts/data is not a package, so the builder is loaded from its path.
_spec = importlib.util.spec_from_file_location(
    "build_tof_germany_dataset", ROOT / "scripts/data/build_tof_germany_dataset.py"
)
build = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(build)


def label_pieces(raw_root: Path, tiles: list, hole_px: int, width_factor: float):
    """Convert the tiles into a throwaway folder and return every piece's length
    in pixels."""
    lengths = []
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        for sub in ["images", "polylines/all", "overlays"]:
            (out / sub).mkdir(parents=True)
        for region, tif in tiles:
            gdf = gpd.read_file(raw_root / region / "SHP" / f"{region}_TOF.shp")
            build.convert_tile(
                tif,
                region,
                build._tile_shapes(gdf, tif),
                out,
                pixel_size_m=0.25,
                crop_px=1000,
                num_points=20,
                min_length_px=40.0,
                max_piece_px=400.0,
                spur_px=40.0,
                width_factor=width_factor,
                hole_px=hole_px,
                overlay=False,
            )
        for npz in sorted((out / "polylines/all").glob("*.npz")):
            for line in np.load(npz)["polylines"]:
                lengths.append(build.path_length(line))
    return np.asarray(lengths)


def main(cfg):
    raw_root = cfg["raw_root"]
    tiles = [
        (region, sorted((raw_root / region / "TOP").glob("TOP_*.tif"))[cfg["tile"]])
        for region in cfg["regions"]
    ]
    print("tiles:", ", ".join(f"{r} {t.name}" for r, t in tiles))
    print("    setting              pieces   under 20 m   length km")
    for name, hole_px, width_factor in cfg["settings"]:
        lengths = label_pieces(raw_root, tiles, hole_px, width_factor)
        km = lengths.sum() * cfg["pixel_size_m"] / 1000
        short = int((lengths * cfg["pixel_size_m"] < 20).sum())
        print(f"    {name:<20} {len(lengths):6d}   {short:10d}   {km:9.2f}")


if __name__ == "__main__":
    cfg = dict(
        raw_root=DATA_ROOT / "tof_germany/raw",
        regions=["BB", "NRW_N", "NRW_S", "SH"],
        tile=5,  # the 6th tile of each region, in name order
        pixel_size_m=0.25,
        # (name, hole_px, width_factor). width_factor=0 leaves only the fixed
        # spur_px cut of 10 m.
        settings=[
            ("fixed 10 m cut only", 0, 0.0),
            ("as in the build", 8000, 2.0),
        ],
    )
    main(cfg)
