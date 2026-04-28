#!/usr/bin/env python3
"""
Plot GPS positions of geotagged JPEGs in UTM meters.

Usage:
    python plot_frames_gps.py /path/to/cam0 [/path/to/cam1 ...]

Each directory's *.jpg files are read via exiftool, projected to UTM,
and scatter-plotted with one color per directory. Hover a point to see
its filename. The matplotlib toolbar provides pan/zoom.
"""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from pyproj import CRS, Transformer
from pyproj.aoi import AreaOfInterest
from pyproj.database import query_utm_crs_info


def read_gps(jpeg_dir: Path):
    jpgs = sorted(jpeg_dir.glob("*.jpg"))
    if not jpgs:
        print(f"[{jpeg_dir}] no *.jpg files", file=sys.stderr)
        return []
    cmd = ["exiftool", "-j", "-n", "-GPSLatitude", "-GPSLongitude",
           *[str(p) for p in jpgs]]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True)
    records = json.loads(out.stdout) if out.stdout.strip() else []
    points = []
    skipped = 0
    for rec in records:
        lat, lon = rec.get("GPSLatitude"), rec.get("GPSLongitude")
        if lat is None or lon is None:
            skipped += 1
            continue
        points.append((Path(rec["SourceFile"]), float(lat), float(lon)))
    if skipped:
        print(f"[{jpeg_dir}] skipped {skipped}/{len(records)} files without GPS",
              file=sys.stderr)
    return points


def project_utm(lats: np.ndarray, lons: np.ndarray):
    crs_list = query_utm_crs_info(
        datum_name="WGS 84",
        area_of_interest=AreaOfInterest(
            west_lon_degree=float(lons.min()),
            south_lat_degree=float(lats.min()),
            east_lon_degree=float(lons.max()),
            north_lat_degree=float(lats.max()),
        ),
    )
    if not crs_list:
        sys.exit("could not determine a UTM zone for the input points")
    utm_crs = CRS.from_epsg(crs_list[0].code)
    transformer = Transformer.from_crs("EPSG:4326", utm_crs, always_xy=True)
    x, y = transformer.transform(lons, lats)
    return np.asarray(x), np.asarray(y), crs_list[0].name


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dirs", nargs="+", type=Path,
                    help="Directories containing *.jpg files with GPS EXIF")
    args = ap.parse_args()

    if shutil.which("exiftool") is None:
        sys.exit("exiftool not found on PATH")

    groups = []  # list[(label, paths, lats, lons)]
    for d in args.dirs:
        if not d.is_dir():
            print(f"not a directory: {d}", file=sys.stderr)
            continue
        pts = read_gps(d)
        if not pts:
            continue
        paths, lats, lons = zip(*pts)
        groups.append((d.name, list(paths), np.array(lats), np.array(lons)))

    if not groups:
        sys.exit("no GPS-tagged JPGs found")

    all_lats = np.concatenate([g[2] for g in groups])
    all_lons = np.concatenate([g[3] for g in groups])
    x_all, y_all, zone_name = project_utm(all_lats, all_lons)

    fig, ax = plt.subplots(figsize=(10, 8))
    scatters, paths_per_scatter = [], []
    cursor = 0
    for label, paths, lats, _lons in groups:
        n = len(paths)
        xs, ys = x_all[cursor:cursor + n], y_all[cursor:cursor + n]
        cursor += n
        sc = ax.scatter(xs, ys, s=14, label=f"{label} ({n})")
        scatters.append(sc)
        paths_per_scatter.append(paths)

    ax.set_aspect("equal")
    ax.set_xlabel("Easting [m]")
    ax.set_ylabel("Northing [m]")
    ax.set_title(f"GPS positions  —  {zone_name}")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=8)

    annot = ax.annotate(
        "", xy=(0, 0), xytext=(12, 12), textcoords="offset points",
        bbox=dict(boxstyle="round", fc="w", alpha=0.9), fontsize=8,
    )
    annot.set_visible(False)

    def on_motion(event):
        if event.inaxes != ax:
            if annot.get_visible():
                annot.set_visible(False)
                fig.canvas.draw_idle()
            return
        for sc, paths in zip(scatters, paths_per_scatter):
            contains, info = sc.contains(event)
            if contains:
                idx = info["ind"][0]
                annot.xy = sc.get_offsets()[idx]
                annot.set_text(paths[idx].name)
                annot.set_visible(True)
                fig.canvas.draw_idle()
                return
        if annot.get_visible():
            annot.set_visible(False)
            fig.canvas.draw_idle()

    fig.canvas.mpl_connect("motion_notify_event", on_motion)
    plt.show()


if __name__ == "__main__":
    main()
