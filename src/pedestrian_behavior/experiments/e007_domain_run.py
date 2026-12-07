"""Short source-only E005 domain-adversarial gradient diagnostic."""

import argparse
from contextlib import closing
import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.autograd import Function
from torch.nn import functional as F

from pedestrian_behavior.accumulation import warmup_lr
from pedestrian_behavior.evaluation import track_cross_entropy
from pedestrian_behavior.training import seed_run

from . import e005_run
from .e001 import CLASSES


LAMBDA = 0.1
BASE_LR = 3e-4
WEIGHT_DECAY = 1e-4
FEATURE_DIM = 128


class _Reverse(Function):
    @staticmethod
    def forward(ctx, value, scale):
        ctx.scale = scale
        return value.view_as(value)

    @staticmethod
    def backward(ctx, gradient):
        return -ctx.scale * gradient, None


def reverse_gradient(value, scale=LAMBDA):
    return _Reverse.apply(value, scale)


class ConditionalDomainHead(nn.Module):
    """Predict ROAD/LOKI from h concatenated with the true-state one-hot."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(FEATURE_DIM + len(CLASSES), 64), nn.GELU(), nn.Linear(64, 2))

    def forward(self, features, labels, scale=LAMBDA):
        state = F.one_hot(labels, num_classes=len(CLASSES)).to(dtype=features.dtype)
        return self.net(torch.cat((reverse_gradient(features, scale), state), dim=-1))


def gradient_reversal_self_check():
    """Check exact feature sign/scale and unchanged domain-head gradients on CPU."""
    torch.manual_seed(0)
    features = torch.randn(5, FEATURE_DIM, requires_grad=True)
    labels = torch.tensor([0, 1, 2, 3, 0])
    domains = torch.tensor([0, 0, 1, 1, 0])
    head = ConditionalDomainHead()
    loss_reversed = F.cross_entropy(head(features, labels), domains)
    feature_gradient = torch.autograd.grad(loss_reversed, features, retain_graph=True)[0]
    head_gradients = torch.autograd.grad(loss_reversed, tuple(head.parameters()), retain_graph=True)
    direct_loss = F.cross_entropy(head.net(torch.cat((features, F.one_hot(labels, 4).float()), -1)), domains)
    direct_feature_gradient = torch.autograd.grad(direct_loss, features, retain_graph=True)[0]
    direct_head_gradients = torch.autograd.grad(direct_loss, tuple(head.parameters()))
    if not torch.allclose(feature_gradient, -LAMBDA * direct_feature_gradient, atol=1e-7, rtol=1e-6):
        raise AssertionError("Gradient reversal did not apply exactly -lambda to h")
    if any(not torch.allclose(a, b, atol=1e-7, rtol=1e-6)
           for a, b in zip(head_gradients, direct_head_gradients)):
        raise AssertionError("Gradient reversal changed domain-head gradients")
    return {"status": "passed", "lambda": LAMBDA, "feature_gradient": "exactly -lambda times direct CE gradient",
            "domain_head_gradient": "unchanged"}


def _logical_support(dataset, indices, source_by_locator):
    """Read only source-training GT for this update; count class-bearing tracks."""
    track_counts, supports = {}, {source: [0] * len(CLASSES) for source in ("road-waymo", "loki")}
    for index in indices:
        source, local = dataset._routes[index]
        sample = dataset.datasets[source].baseline[local]
        locator = sample["locator"]
        if source_by_locator[locator] != source:
            raise ValueError("Training locator/source mismatch")
        labels, valid = sample["targets"], sample["gt_valid"].bool()
        counts = [int(((labels == c) & valid).sum()) for c in range(len(CLASSES))]
        track_counts[locator] = counts
        for c, count in enumerate(counts):
            supports[source][c] += int(count > 0)
    shared = [c for c in range(len(CLASSES)) if all(supports[s][c] for s in supports)]
    return track_counts, supports, shared


def _frame_weights(batch, track_counts, supports, shared, source_by_locator, device):
    targets = batch["targets"].to(device)
    valid = batch["gt_valid"].to(device) & ~batch["padding_mask"].to(device)
    weights = torch.zeros_like(targets, dtype=torch.float32)
    if not shared:
        return targets, valid, weights
    classes = len(shared)
    for b, locator in enumerate(batch["locators"]):
        source = source_by_locator[locator]
        for c in shared:
            frame_count = track_counts[locator][c]
            if frame_count:
                cell_tracks = supports[source][c]
                weights[b][valid[b] & (targets[b] == c)] = 1.0 / (2 * classes * cell_tracks * frame_count)
    return targets, valid, weights


def _balance_description():
    return ("Within each logical update, use true training GT only. For each behavior represented in both sources, "
            "average per-track mean domain CE equally over ROAD and LOKI, then average these source/class cells "
            "equally. Classes absent from either source in that update are omitted; padding and unlabeled slots "
            "have zero weight.")


def run(args):
    if args.device == "cuda":
        raise ValueError("This gradient smoke is intentionally source-only CPU; no CUDA path")
    if args.updates < 1 or args.tracks_per_source < 1:
        raise ValueError("updates and tracks-per-source must be positive")
    self_check = gradient_reversal_self_check()
    seed_info = seed_run(args.seed)
    torch.set_num_threads(args.cpu_threads)

    args.source, args.arm, args.aalto_fast = "joint", "g-rgb-utonia", False
    prepared = e005_run.assembly(args)
    training = prepared["dataset"]("joint", "training")
    source_by_locator = {entry["locator"]: entry["source"] for entry in training.entries}
    batch_profile = {"max_tracks": prepared["config"]["batching"]["max_tracks"]}
    prefetch_workers = max(1, prepared["config"]["batching"]["prefetch_microbatches"])
    batches = e005_run.JointSpatialBatches(
        training, batch_profile, training=True, seed=args.seed,
        prefetch=True, prefetch_workers=prefetch_workers,
        source_batch_size=args.tracks_per_source)

    device = torch.device("cpu")
    model = prepared["build_model"]().to(device)
    domain_head = ConditionalDomainHead().to(device)
    optimizer = torch.optim.AdamW(
        [{"params": model.parameters(), "lr": BASE_LR},
         {"params": domain_head.parameters(), "lr": BASE_LR}],
        lr=BASE_LR, weight_decay=WEIGHT_DECAY, betas=(0.9, 0.999), eps=1e-8)
    warmup_steps = 3 * math.ceil(len(training) / 64)
    output = args.output.resolve()
    root = (args.outputs_root.resolve() / "experiments/E007/runs").resolve()
    if not output.is_relative_to(root) or output == root:
        prepared["close"]()
        raise ValueError("Choose a fresh output directory under outputs/experiments/E007/runs")
    output.mkdir(parents=True, exist_ok=False)
    config = {
        "experiment": "E007-domain-adversarial-gradient-smoke", "seed": args.seed,
        "source": "joint ROAD-Waymo + LOKI training split only", "held_out_or_target_paths": False,
        "backbone": "E005 full g-rgb-utonia BiLSTM model; frozen encoder features from existing E005 caches",
        "representation": "E005 final_norm output h, 128 dimensions",
        "domain_head": {"input": "concat(h, one_hot(true_behavior))", "layers": [132, 64, 2],
                        "activation": "GELU", "gradient_reversal_on": "h only"},
        "lambda": LAMBDA, "updates": args.updates, "tracks_per_source_per_update": args.tracks_per_source,
        "behavior_objective": "existing track-averaged four-state CE",
        "domain_balance": _balance_description(),
        "optimizer": {"type": "AdamW", "betas": [0.9, 0.999], "eps": 1e-8,
                      "weight_decay": WEIGHT_DECAY,
                      "E005_model_lr": BASE_LR, "E005_model_warmup": "3 epochs over 64-track joint updates",
                      "domain_head_lr": BASE_LR, "domain_head_warmup": "none; fixed LR from update 1",
                      "clip_norm": 1.0},
        "gradient_norm_units": "L2 norm over h gradients at accepted GT slots, pooled by sum of squares across physical microbatches in one logical update",
        "self_check": self_check, "seed_settings": seed_info,
        "caches": prepared["config"]["caches"], "joint_profile": prepared["config"]["joint_profile"],
    }
    (output / "config.json").write_text(json.dumps(config, indent=2, allow_nan=False) + "\n")
    rows = []
    model.train()
    domain_head.train()
    try:
        with (output / "steps.jsonl").open("w") as log:
            for step, indices in enumerate(batches, start=1):
                if step > args.updates:
                    break
                count = len(indices)
                track_counts, supports, shared = _logical_support(training, indices, source_by_locator)
                for group in optimizer.param_groups:
                    group["lr"] = warmup_lr(BASE_LR, step, warmup_steps) if group is optimizer.param_groups[0] else BASE_LR
                optimizer.zero_grad(set_to_none=True)
                behavior_total = domain_total = domain_correct = domain_mass = 0.0
                behavior_norm_sq = domain_scaled_norm_sq = 0.0
                seen = microbatches = 0
                with closing(batches.microbatches(indices)) as physical:
                    for batch in physical:
                        captured = []
                        hook = model.final_norm.register_forward_hook(lambda _module, _inputs, value: captured.append(value))
                        try:
                            logits = model(batch)
                        finally:
                            hook.remove()
                        if len(captured) != 1:
                            raise RuntimeError("Expected one E005 final_norm feature tensor")
                        features = captured[0]
                        if features.shape[-1] != FEATURE_DIM or not torch.isfinite(features).all():
                            raise ValueError("Invalid E005 h tensor")
                        targets = batch["targets"].to(device)
                        gt_valid = batch["gt_valid"].to(device)
                        padding = batch["padding_mask"].to(device)
                        losses = track_cross_entropy(logits, targets, gt_valid, padding)
                        behavior_loss = losses.sum() / count

                        labels, valid, weights = _frame_weights(batch, track_counts, supports, shared,
                                                                source_by_locator, device)
                        selected = valid & (weights > 0)
                        if selected.any():
                            flat_labels = labels[selected]
                            flat_features = features[selected]
                            track_domains = torch.tensor([0 if source_by_locator[x] == "road-waymo" else 1
                                                          for x in batch["locators"]], dtype=torch.long,
                                                         device=device)
                            domains = track_domains[:, None].expand_as(labels)[selected]
                            flat_weights = weights[selected]
                            domain_logits = domain_head(flat_features, flat_labels, LAMBDA)
                            frame_loss = F.cross_entropy(domain_logits, domains, reduction="none")
                            domain_loss = (frame_loss * flat_weights).sum()
                            domain_correct += float(((domain_logits.argmax(-1) == domains) * flat_weights).sum().detach())
                            domain_mass += float(flat_weights.sum().detach())
                            scaled_domain_grad = torch.autograd.grad(domain_loss, features, retain_graph=True)[0]
                            domain_scaled_norm_sq += float(scaled_domain_grad.detach().double().square().sum())
                            domain_total += float(domain_loss.detach().double())
                        else:
                            domain_loss = features.sum() * 0.
                        behavior_grad = torch.autograd.grad(behavior_loss, features, retain_graph=True)[0]
                        behavior_norm_sq += float(behavior_grad.detach().double().square().sum())
                        (behavior_loss + domain_loss).backward()
                        behavior_total += float(losses.detach().double().sum())
                        seen += len(losses)
                        microbatches += 1
                        del logits, features, losses, behavior_grad, batch
                if seen != count:
                    raise ValueError("Logical update track count changed during microbatching")
                # Keep the new head's ordinary gradients from changing E005's global clipping scale.
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                torch.nn.utils.clip_grad_norm_(domain_head.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                behavior_norm = math.sqrt(behavior_norm_sq)
                domain_scaled_norm = math.sqrt(domain_scaled_norm_sq)
                row = {
                    "update": step, "tracks": count, "tracks_by_source": {"road-waymo": args.tracks_per_source,
                                                                                 "loki": args.tracks_per_source},
                    "behavior_ce_track_mean": behavior_total / count,
                    "domain_ce_track_class_balanced": domain_total if domain_mass else None,
                    "domain_accuracy_track_class_balanced": domain_correct / domain_mass if domain_mass else None,
                    "domain_weight_mass": domain_mass,
                    "class_support_tracks": supports, "balanced_classes": [CLASSES[c] for c in shared],
                    "physical_microbatches": microbatches,
                    "gradient_l2_at_h": {"behavior": behavior_norm,
                                          "domain_raw": domain_scaled_norm / LAMBDA,
                                          "domain_scaled_lambda_0.1": domain_scaled_norm,
                                          "scaled_domain_over_behavior": domain_scaled_norm / max(behavior_norm, 1e-30)},
                    "learning_rate": {"E005_model": optimizer.param_groups[0]["lr"],
                                      "domain_head": optimizer.param_groups[1]["lr"]},
                }
                log.write(json.dumps(row, allow_nan=False) + "\n")
                log.flush()
                rows.append(row)
                print(json.dumps(row, allow_nan=False), flush=True)
        summary = {"config": config, "completed_updates": len(rows),
                   "gradient_ratio_mean": sum(r["gradient_l2_at_h"]["scaled_domain_over_behavior"] for r in rows) / len(rows),
                   "domain_updates_with_shared_class_support": sum(bool(r["balanced_classes"]) for r in rows),
                   "steps": str(output / "steps.jsonl")}
        (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    finally:
        prepared["close"]()
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=("joint",), default="joint")
    parser.add_argument("--arm", choices=("g-rgb-utonia",), default="g-rgb-utonia")
    parser.add_argument("--device", choices=("cpu",), default="cpu")
    parser.add_argument("--outputs-root", type=Path, default=Path("outputs"))
    parser.add_argument("--loki-cache", type=Path, required=True)
    parser.add_argument("--road-cache", type=Path, required=True)
    parser.add_argument("--joint-profile", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=8)
    parser.add_argument("--tracks-per-source", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cpu-threads", type=int, default=2)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
