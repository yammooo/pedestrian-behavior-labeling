"""Prepare the sensor panels for the internal spatial-branches figure."""

import json
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image

from pedestrian_behavior.evaluation import load_predictions
from pedestrian_behavior.experiments.e005_cache import rgb_crop_box
from pedestrian_behavior.experiments.e006b_euro_pvi import EuroPVIAdapter, _box_row, _model_xyz
from pedestrian_behavior.inspection.feature_probe import square_crop, voxel_sample

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle


OUTPUT = Path("outputs/paper/figures/spatial-branches")
ARCHIVE = Path("outputs/experiments/E006b/runs/euro-pvi-assessment-20261123-113400/road-waymo-predictions.npz")
ROOT = Path.home() / "Downloads/ped_intention_1000"
SEQUENCE, PERSON, FRAME = "train/0349", "2416", 63
TARGET, STAGE3, STAGE5 = "#aa392f", "#b17832", "#57365e"
RADIUS, HALF_VIEW = 20, 22


def pooled_positions(points, grid):
    """Reconstruct coordinates with Utonia's stride-2 grid means, without feature inference."""
    levels = {}
    for stage in range(2, 6):
        grid, inverse, count = np.unique(grid // 2, axis=0, return_inverse=True, return_counts=True)
        points = np.column_stack([np.bincount(inverse, weights=axis) / count for axis in points.T]).astype(np.float32)
        levels[stage] = points * 5
    return levels


def panel(width, height):
    figure = plt.figure(figsize=(width, height), facecolor="white")
    axes = figure.add_axes((0, 0, 1, 1), aspect="equal")
    axes.set_axis_off()
    return figure, axes


def save(figure, filename):
    figure.savefig(OUTPUT / filename, dpi=330)
    plt.close(figure)


def mark_pedestrian(axes, x, y):
    axes.add_patch(Circle((x, y), RADIUS, fill=False, ec="#63727a", lw=1.5, linestyle="--"))
    axes.scatter(x, y, s=96, c=TARGET, edgecolors="white", linewidths=1.55, zorder=5)


def rectangle_macro(box):
    x0, y0, x1, y1 = box
    return f"({x0:.5f},{1-y1:.5f}) rectangle ({x1:.5f},{1-y0:.5f})"


def main():
    sample = EuroPVIAdapter(ROOT).load_sequence(SEQUENCE)
    track = next(row for row in sample["tracks"] if row["track_id"] == PERSON)
    saved = next(row for row in load_predictions(ARCHIVE) if row["locator"] == track["locator"])
    assert track["frame_indices"] == saved["frame_indices"]
    slot = track["frame_indices"].index(FRAME)
    window = slice(slot - 3, slot + 4)
    rgb, lidar = (saved["source_flags"][f"{name}_valid"][window].astype(int) for name in ("rgb", "lidar"))
    assert len(rgb) == len(lidar) == 7 and rgb[3] == lidar[3] == 1
    row = track["rows"][slot]
    box, _ = _box_row(row)
    with Image.open(ROOT / row["rgb"]) as source:
        image = source.convert("RGB")
    crop, detail = square_crop(image, box, expansion=3.)
    assert crop.shape == (256, 256, 3) and detail["valid"]
    crop_box = rgb_crop_box(box, image.size, detail["bounds_pixels"])
    OUTPUT.mkdir(parents=True, exist_ok=True)
    image.save(OUTPUT / "rgb.png")
    Image.fromarray(np.rint(255 * np.clip(crop, 0, 1)).astype(np.uint8)).save(OUTPUT / "crop.png")

    sweep = np.load(ROOT / row["lidar"], allow_pickle=False)
    xyz = _model_xyz(sweep[:, :3])
    person = sample["frames"][FRAME]["agents_by_id"][PERSON]
    center = _model_xyz(np.asarray([person["cam_pos"]]))[0]
    scaled = np.column_stack((xyz * np.float32(.2), np.zeros(len(xyz), np.float32)))
    selected, _, grid = voxel_sample(scaled, grid_size=.01)
    levels = pooled_positions(scaled[selected, :3], grid)

    # View forward to the right, with the same lateral extent in both panels.
    width, height = 3.8, 2.3928
    figure, axes = panel(width, height)
    inside = np.square(xyz[:, :2] - center[:2]).sum(axis=1) <= RADIUS ** 2
    axes.scatter(*xyz[~inside, :2].T, s=.60, c="#74828c", alpha=.80, linewidths=0)
    axes.scatter(*xyz[inside, :2].T, s=.52, c="#435660", alpha=.73, linewidths=0)
    mark_pedestrian(axes, *center[:2])
    left = center[0] - HALF_VIEW
    axes.set(xlim=(left, left + 2 * HALF_VIEW * width / height),
             ylim=(center[1] - HALF_VIEW, center[1] + HALF_VIEW))
    save(figure, "sweep.png")

    figure, axes = panel(2.5, 2.5)
    token_counts = {}
    for stage, color, size in ((3, STAGE3, 2), (5, STAGE5, 9)):
        relative = levels[stage] - center
        cropped = relative[np.square(relative[:, :2]).sum(axis=1) <= RADIUS ** 2]
        token_counts[stage] = len(cropped)
        axes.scatter(*cropped[:, :2].T, s=size, c=color, alpha=.62, linewidths=0)
    assert 0 < token_counts[5] < token_counts[3]
    mark_pedestrian(axes, 0, 0)
    axes.set(xlim=(-HALF_VIEW, HALF_VIEW), ylim=(-HALF_VIEW, HALF_VIEW))
    save(figure, "tokens.png")

    # Show one measured 5 cm-high slice. Use the tile with the most returns.
    cells = np.floor(scaled[:, :3].astype(np.float64) / .01).astype(np.int64)
    tiles, inverse, counts = np.unique(np.c_[cells[:, :2] // 7, cells[:, 2]], axis=0,
                                      return_inverse=True, return_counts=True)
    tile = int(counts.argmax())
    show = inverse == tile
    kept = np.zeros(len(xyz), dtype=bool)
    kept[selected] = True
    kept &= show
    origin = tiles[tile, :2] * 7
    positions = scaled[:, :2] / .01 - origin
    assert 0 < kept.sum() < show.sum()
    figure, axes = panel(2.2, 2.2)
    for tick in range(8):
        axes.axhline(tick, color="#ccd3d7", lw=.65)
        axes.axvline(tick, color="#ccd3d7", lw=.65)
    axes.scatter(*positions[show].T, c="#849098", s=8, alpha=.66, linewidths=0)
    axes.scatter(*positions[kept].T, c=STAGE5, s=17, linewidths=0)
    axes.set(xlim=(-.08, 7.08), ylim=(-.08, 7.08))
    save(figure, "grid.png")

    definitions = {
        "FullBox": rectangle_macro(box), "CropBox": rectangle_macro(crop_box),
        "RGBFlags": ",".join(map(str, rgb)), "LiDARFlags": ",".join(map(str, lidar)),
    }
    (OUTPUT / "example.tex").write_text("".join(f"\\def\\{k}{{{v}}}\n" for k, v in definitions.items()))
    evidence = {"sequence": SEQUENCE, "pedestrian": PERSON, "native_frame": FRAME,
                "native_frames_in_strip": track["frame_indices"][window], "rgb": rgb.tolist(),
                "lidar": lidar.tolist(), "predictions_archive": str(ARCHIVE), "token_counts": token_counts,
                "token_counts_before_crop": {stage: len(levels[stage]) for stage in token_counts},
                "token_positions": "Reconstructed from the published grid pooling. No encoder features plotted."}
    (OUTPUT / "example.json").write_text(json.dumps(evidence, indent=2) + "\n")


if __name__ == "__main__":
    main()
