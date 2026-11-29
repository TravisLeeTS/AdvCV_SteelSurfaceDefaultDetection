"""Test whether six trained fusion checkpoints use image-specific branch weights on validation."""
import argparse
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import openvino as ov
from openvino import opset13

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(".ultralytics").resolve()))
from cpu_study.head_calibration import load_annotations
from cpu_study.heads import grouped_draws
from steel.common import SCORE_FLOOR, put, read, sha
from steel.data import gray_image
from steel.export import compile_cpu
from steel.geometry import prepare
from steel.hardware import pin_cpu
from steel.ir import checked_bundle
from steel.metrics import match_image, summarize
from steel.post import finish
from steel.uncertainty import bootstrap_metrics


def gate_outputs(graph):
    nodes = {node.get_friendly_name(): node for node in graph.get_ordered_ops()}
    outputs = []
    for layer in (12, 15):  # P4 then P3; the two columns scale top-down and lateral features.
        node = nodes[f"__module.neck.layers.{layer}/aten::mul/Multiply"]
        if node.get_type_name() != "Multiply" or list(node.output(0).shape) != [1, 2]:
            raise ValueError(f"Unexpected fusion multiplier at layer {layer}")
        outputs.append(node.output(0))
    return outputs


def compiled_request(graph, path):
    ov.save_model(graph, path, compress_to_fp16=False)
    compiled, _ = compile_cpu(path, 4)
    return compiled.create_infer_request()


def training_means(graph, train_images, work):
    probe = ov.Model(gate_outputs(graph), graph.get_parameters())
    request = compiled_request(probe, work / "probe.xml")
    weights = []
    for image in train_images:
        tensor, _ = prepare(image, 480)
        result = request.infer(tensor)
        weights.append(np.stack([result[0][0], result[1][0]]))
    weights = np.stack(weights)
    np.testing.assert_allclose(weights.sum(axis=2), 2, rtol=0, atol=5e-7)
    if not (np.ptp(weights, axis=0) > 0).all():
        raise ValueError("An unmodified gate returned a constant on the training split")
    return np.mean(weights, axis=0, dtype=np.float64).astype(np.float32)


def fixed_request(graph, values, work):
    modified = graph.clone()
    for output, pair in zip(gate_outputs(modified), values, strict=True):
        output.replace(opset13.constant(pair.reshape(1, 2)).output(0))
    return compiled_request(modified, work / "fixed.xml")


def evaluate(request, rows, images, draws):
    events = []
    for row, image in zip(rows, images, strict=True):
        tensor, transform = prepare(image, 480)
        output = request.infer(tensor)[0]
        detections, _ = finish(output, "one", SCORE_FLOOR, transform, image.shape)
        events.append(match_image(row, detections))
    estimate = summarize(events)["map5095"]
    estimates = bootstrap_metrics(events, SCORE_FLOOR, draws)["map5095"]
    np.testing.assert_allclose(estimates[0], estimate, atol=1e-8, rtol=0)
    return estimate, estimates[1:]


def run(data, artifacts, output):
    pin_cpu(4)
    train = load_annotations(data, "train")
    val = load_annotations(data, "val")
    for row in train + val:
        if sha(data / row["image"]) != row["image_sha"]:
            raise ValueError(f"Image hash mismatch for {row['id']}")
    train_images = [gray_image(data, row) for row in train]
    val_images = [gray_image(data, row) for row in val]
    sampling = {"draws": 1000, "seed": 5122026}
    groups, weights = grouped_draws(val, sampling)
    # The leading unit-weight draw checks the point estimate against the ordinary scorer.
    draws = np.vstack([np.ones(len(val), dtype=np.int16), weights.astype(np.int16)])
    record = {
        "evaluation": "Post-hoc validation only. Frozen one-to-one FP32 OpenVINO graphs at 480 pixels; mAP50-95.",
        "comparisons": "Learned minus training-mean gates (primary); learned minus two unit gates (diagnostic).",
        "sampling": {**sampling, "groups": len(groups), "interval": "Paired percentile 95%, conditional on fitted checkpoints and gate constants."},
        "split_images": {"train": len(train), "val": len(val)},
        "manifest_sha256": {split: sha(data / f"{split}.json") for split in ("train", "val")},
        "runs": {}, "validation_differences_pp": {},
    }
    core = ov.Core()
    with TemporaryDirectory() as directory:
        work = Path(directory)
        for model in ("C", "D"):
            differences = {"train_mean": [], "unit": []}
            for seed in range(3):
                name = f"{model}{seed}"
                folder, bundle = checked_bundle(artifacts / "runs" / name, "one", 480)
                xml = folder / "model.xml"
                graph = core.read_model(xml)
                means = training_means(graph, train_images, work)
                compiled, _ = compile_cpu(xml, 4)
                learned, learned_draws = evaluate(compiled.create_infer_request(), val, val_images, draws)
                archived = read(artifacts / "study" / "val" / f"{name}-openvino-one-480" / "quality.json")
                np.testing.assert_allclose(learned, archived["metrics"]["map5095"], atol=1e-5, rtol=0)
                scores = {"learned": learned}
                for mode, constants in (("train_mean", means), ("unit", np.ones_like(means))):
                    fixed, fixed_draws = evaluate(fixed_request(graph, constants, work), val, val_images, draws)
                    scores[mode] = fixed
                    differences[mode].append(100 * (learned_draws - fixed_draws))
                record["runs"][name] = {
                    "checkpoint_sha256": bundle["checkpoint_sha"],
                    "graph_bundle_sha256": bundle["bundle_sha"],
                    "train_means_p4_p3": means.tolist(), "map5095": scores,
                }
                print(name, {k: round(100 * v, 3) for k, v in scores.items()}, flush=True)
            record["validation_differences_pp"][model] = {}
            for mode, per_seed_draws in differences.items():
                per_seed = []
                for seed in range(3):
                    scores = record["runs"][f"{model}{seed}"]["map5095"]
                    per_seed.append(100 * (scores["learned"] - scores[mode]))
                interval = np.percentile(np.mean(per_seed_draws, axis=0), [2.5, 97.5])
                record["validation_differences_pp"][model][mode] = {
                    "per_seed": per_seed, "mean": float(np.mean(per_seed)), "interval": interval.tolist(),
                }
    put(output, record)
    print(f"Saved {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--output", type=Path, default=Path(".review/fusion-gate-ablation.json"))
    args = parser.parse_args()
    run(args.data, args.artifacts, args.output)
