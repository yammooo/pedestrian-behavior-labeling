"""Freeze a blinded local bundle for the Euro-PVI crossing annotation pilot."""

import argparse
import csv
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from pedestrian_behavior.data.preparation import checksum
from pedestrian_behavior.evaluation import load_predictions
from pedestrian_behavior.inspection.feature_probe import square_crop

SEED = 20261209
LTT = Path("outputs/experiments/E006c/runs/euro-pvi-road-ce-e11-20261127-144813/cluster-ltt-zero-fit.json")
FOLDS = Path("outputs/experiments/E006c/split-sensitivity-20261205/fold-plan.json")
PREDICTIONS = Path("outputs/experiments/E006c/paper-min-ce-20261208/euro-pvi/road-full-e11")
KNOWN = {"train/0140", "train/0251", "train/0306", "train/0191", "train/0205", "train/0209"}
COLORS = {"crossing": (235, 75, 65), "neutral": (255, 255, 255)}


def _read_predictions():
    rows = {}
    for fold in range(5):
        path = PREDICTIONS / f"fold-{fold:02d}" / f"budget-0000-draw-{fold:02d}" / "assessment-predictions.npz"
        for row in load_predictions(path):
            if row["locator"] in rows:
                raise ValueError(f"Duplicate prediction locator in fold archives")
            rows[row["locator"]] = (fold, row)
    if len(rows) != 1000:
        raise ValueError(f"Expected 1,000 fold predictions, found {len(rows)}")
    return rows


def _csv_tracks(root):
    grouped = {}
    with (root / "labels/frames.csv").open(newline="") as source:
        for row in csv.DictReader(source):
            key = (int(row["seq"]), int(row["inst_id"]))
            grouped.setdefault(key, []).append(row)
    return grouped


def _reference(rows, pred):
    native = sorted(rows, key=lambda x: int(x["frame"]))
    # E006b samples every second native frame, starting from the track's first frame.
    selected = native[::2]
    if len(selected) != len(pred["targets"]):
        raise ValueError(f"Native labels and saved 5 Hz predictions differ at {native[0]['seq']}/{native[0]['inst_id']}")
    labels = []
    for row in selected:
        labels.append(-1 if not row["label"] else int(row["label"] == "crossing"))
    mask = np.asarray(pred["gt_valid"], dtype=bool)
    target_binary = np.asarray(pred["targets"]) == 3
    if not np.array_equal(np.asarray(labels, dtype=bool)[mask], target_binary[mask]):
        raise ValueError("Native Euro-PVI labels do not match frozen assessment predictions")
    return native, labels, mask


def _binary(pred):
    logits = np.asarray(pred["logits"], dtype=np.float64)
    logits -= logits.max(axis=1, keepdims=True)
    prob = np.exp(logits); prob /= prob.sum(axis=1, keepdims=True)
    return prob[:, 3] >= prob[:, :3].sum(1), np.maximum(prob[:, 3], prob[:, :3].sum(1))


def _sample(rows, fold, rng, excluded):
    groups = {}
    for locator, (row_fold, pred) in rows.items():
        if row_fold != fold:
            continue
        ident = json.loads(locator)
        group = pred["group"]
        if group in excluded:
            continue
        ref = (np.asarray(pred["targets"])[np.asarray(pred["gt_valid"], bool)] == 3)
        if not len(ref):
            continue
        crossing = bool(ref.any())
        groups.setdefault(group, []).append((locator, group, len(pred["targets"]), crossing, pred))
    candidates = list(groups)
    for _ in range(1000):
        chosen_groups = rng.choice(candidates, 12, replace=False).tolist()
        chosen = [groups[group][int(rng.integers(len(groups[group])))] for group in chosen_groups]
        if sum(item[3] for item in chosen) % 2 == 0:
            break
    else:
        raise ValueError(f"Could not sample paired tracks for fold {fold}")
    pairs = []
    for presence in (False, True):
        subset = sorted([x for x in chosen if x[3] == presence], key=lambda x: (x[2], x[0]))
        pairs.extend(zip(subset[::2], subset[1::2]))
    if len(pairs) != 6:
        raise ValueError("Sample does not form six pairs")
    tasks = []
    for i, (a, b) in enumerate(pairs):
        pair = f"f{fold}-p{i:02d}"
        order = [a, b]; rng.shuffle(order)
        for item, condition in zip(order, ("manual", "assisted")):
            tasks.append((item, pair, condition))
    return tasks


def _frame(root, row):
    path = root / row["rgb"] if row.get("rgb") else None
    available = bool(path and path.exists())
    image = Image.open(path).convert("RGB") if available else Image.new("RGB", (1280, 806), "#30343b")
    d = ImageDraw.Draw(image)
    try:
        box = [float(row[k]) for k in ("bbox_x0", "bbox_y0", "bbox_x1", "bbox_y1")]
        if available and np.isfinite(box).all() and box[2] > box[0] and box[3] > box[1]:
            d.rectangle(box, outline=COLORS["neutral"], width=3)
            pixels, _ = square_crop(image, np.asarray(box) / np.tile(image.size, 2), expansion=3., output_size=480)
            crop = Image.fromarray(np.uint8(np.clip(pixels, 0, 1) * 255)) if pixels is not None else None
        else:
            crop = None
    except (ValueError, TypeError):
        crop = None
    if crop is None:
        crop = Image.new("RGB", (480, 480), "#30343b")
        ImageDraw.Draw(crop).text((20, 220), "RGB / target box unavailable", fill="white")
    if not available:
        d.text((40, 390), "RGB unavailable", fill="white")
    return image.resize((800, 504)), crop


def _bev(root, row):
    canvas = Image.new("RGB", (480, 480), "#111820")
    draw = ImageDraw.Draw(canvas)
    draw.ellipse((4, 4, 476, 476), outline="#89929c")
    draw.text((12, 12), "LiDAR BEV · 40 m", fill="#d7dee5")
    path = root / row["lidar"] if row.get("lidar") else None
    try:
        points = np.load(path, mmap_mode="r") if path and path.exists() else None
        center = np.asarray([float(row[k]) for k in ("cam_x", "cam_y", "cam_z")])
        if points is None or not np.isfinite(center).all():
            raise ValueError
        rel = np.asarray(points[:, :3], dtype=np.float32) - center
        valid = np.isfinite(rel).all(1) & (rel[:, 0]**2 + rel[:, 2]**2 <= 400)
        xy = rel[valid][:, [0, 2]]
        px = np.clip(np.rint(240 + xy[:, 0] * 11), 0, 479).astype(int)
        py = np.clip(np.rint(240 - xy[:, 1] * 11), 0, 479).astype(int)
        for x, y in zip(px, py):
            draw.point((x, y), fill="#b7d7e8")
        draw.ellipse((234, 234, 246, 246), outline="#ffffff", width=2)
    except (ValueError, OSError, TypeError, IndexError):
        draw.text((100, 235), "LiDAR unavailable", fill="#d7dee5")
    return canvas


def _video(root, rows, out):
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-loglevel", "error", "-y", "-threads", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1080x540", "-r", "10", "-i", "-", "-an", "-c:v", "libx264", "-threads", "1", "-preset", "ultrafast", "-crf", "24", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)]
    process = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    font = ImageFont.load_default(size=18)
    try:
        for row in rows:
            full, crop = _frame(root, row)
            canvas = Image.new("RGB", (1080, 540), "#11151b")
            canvas.paste(full, (0, 30)); canvas.paste(crop.resize((246, 246)), (820, 30)); canvas.paste(_bev(root, row).resize((246, 246)), (820, 282))
            d = ImageDraw.Draw(canvas)
            d.text((20, 8), "Full scene · target box", fill="white", font=font)
            d.text((830, 8), "3× target crop", fill="white", font=font)
            d.text((830, 260), "Pedestrian-centered LiDAR", fill="white", font=font)
            process.stdin.write(np.asarray(canvas).tobytes())
    finally:
        process.stdin.close()
    if process.wait():
        raise RuntimeError(f"ffmpeg failed for {out.name}")


def prepare(root, output):
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite study bundle: {output}")
    predictions = _read_predictions()
    track_rows = _csv_tracks(root)
    fold_plan = json.loads(FOLDS.read_text())
    expected_groups = [set(fold["evaluation_groups"]) for fold in fold_plan["folds"]]
    for locator, (fold, pred) in predictions.items():
        if pred["group"] not in expected_groups[fold]:
            raise ValueError("Saved ROAD prediction is assigned to the wrong evaluation fold")
    ltt = json.loads(LTT.read_text())
    if ltt.get("checkpoint_sha256") != "ea6ca8f191063a6674ba03d526a6543e4aaeebf0620fa0ea89d593b7e5b42531":
        raise ValueError("LTT cutoffs do not match the frozen ROAD epoch-11 checkpoint")
    thresholds = [float(x["selected_calibration"]["threshold"]) for x in ltt["results"]["binary"]["folds"]]
    excluded = set(KNOWN)
    for locator, (_, pred) in predictions.items():
        ident = json.loads(locator)
        if f"train/{ident['seq']:04d}" in KNOWN:
            excluded.add(pred["group"])
    rng = np.random.default_rng(SEED)
    timed = []
    for fold in range(5):
        timed.extend(_sample(predictions, fold, rng, excluded))
    assignments = []
    for item, pair, condition in timed:
        assignments.append((item, pair, condition))
    rng.shuffle(assignments)
    tasks = []
    media_dir = output / "media"
    media_dir.mkdir(parents=True)
    # Four practice records come from unused groups, with equal manual/assisted conditions.
    study_groups = {item[1] for item, _, _ in assignments}
    practices = []
    candidates = [(loc, pred["group"], pred) for loc, (fold,pred) in predictions.items()]
    for loc, group, pred in candidates:
        if group not in study_groups | KNOWN:
            practices.append((loc, group, pred))
    rng.shuffle(practices)
    chosen_practice, used_groups = [], set()
    for loc, group, pred in practices:
        if group in used_groups:
            continue
        _, confidence = _binary(pred)
        if len(chosen_practice) in (1, 3) and np.all(confidence >= thresholds[predictions[loc][0]]):
            continue
        chosen_practice.append((loc, group, pred)); used_groups.add(group)
        if len(chosen_practice) == 4:
            break
    if len(chosen_practice) != 4:
        raise ValueError("Could not find four distinct practice groups with two reviewable assisted tracks")
    for i, (loc, group, pred) in enumerate(chosen_practice):
        condition = "manual" if i in (0, 2) else "assisted"
        assignments.insert(i, ((loc, group, len(pred["targets"]), False, pred), f"practice-{i//2}", condition))
    for i, (item, pair, condition) in enumerate(assignments):
        locator, group, _, _, pred = item
        ident = json.loads(locator)
        rows = sorted(track_rows[(ident["seq"], ident["inst_id"])], key=lambda r: int(r["frame"]))
        native, reference, valid = _reference(rows, pred)
        predicted, confidence = _binary(pred)
        threshold = thresholds[predictions[locator][0]]
        accepted = confidence >= threshold
        initial = [int(x) if ok else -1 for x, ok in zip(predicted, accepted)] if condition == "assisted" else [-1] * len(predicted)
        auto = condition == "assisted" and bool(accepted.all())
        media = None
        if not auto:
            media = f"track-{i:03d}.mp4"
            _video(root, native, media_dir / media)
        tasks.append({"id": f"track-{i:03d}", "practice": i < 4, "condition": condition,
            "fold": predictions[locator][0], "group": json.loads(group), "pair": pair, "locator": locator,
            "initial": initial, "reference": [int(x) if m else -1 for x,m in zip(reference,valid)],
            "auto": auto, "media": media})
    provenance = {"seed": SEED, "checkpoint_sha256": "ea6ca8f191063a6674ba03d526a6543e4aaeebf0620fa0ea89d593b7e5b42531",
        "fold_plan_sha256": checksum(FOLDS), "ltt_sha256": checksum(LTT), "dataset_root": str(root.resolve()),
        "thresholds_by_fold": thresholds, "prediction_root": str(PREDICTIONS.resolve()),
        "prediction_sha256_by_fold": [checksum(PREDICTIONS / f"fold-{fold:02d}" / f"budget-0000-draw-{fold:02d}" / "assessment-predictions.npz") for fold in range(5)],
        "native_fps": 10,
        "annotation_fps": 5}
    output.mkdir(parents=True, exist_ok=True)
    (output / "manifest.json").write_text(json.dumps({"provenance": provenance, "tasks": tasks}, indent=2) + "\n")
    return tasks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    tasks = prepare(args.dataset, args.output)
    print(f"Prepared {sum(not x['practice'] for x in tasks)} study tasks and {sum(x['practice'] for x in tasks)} practice tasks")


if __name__ == "__main__":
    main()
