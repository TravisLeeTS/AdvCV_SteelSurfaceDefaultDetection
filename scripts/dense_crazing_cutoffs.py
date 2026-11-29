"""Count matched crazing objects and all-class false boxes at two saved score cutoffs."""
import argparse
import csv
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(".ultralytics").resolve()))
from cpu_study.head_calibration import load_annotations
from steel.bench import read_predictions
from steel.common import SCORE_FLOOR, read, sha, table
from steel.metrics import events, summarize


def score_floor_rows(data, artifacts):
    rows = load_annotations(data, "test")
    with (artifacts / "cpu-extension/tables/test-paths.csv").open(newline="", encoding="utf-8") as stream:
        operating = [row for row in csv.DictReader(stream)
                     if row["model"] == "B" and row["runtime"] == "openvino" and row["head"] == "dense"]
    if {row["run"] for row in operating} != {"B0", "B1", "B2"} or len(operating) != 3:
        raise ValueError("Expected one published dense path for each of the three B seeds")
    for path in operating:
        directory = artifacts / "study/test" / f"{path['run']}-openvino-dense-480"
        source = directory / "predictions.jsonl.gz"
        quality = read(directory / "quality.json")
        if sha(source) != quality["predictions_sha"] or quality["metadata"]["floor"] != SCORE_FLOOR:
            raise ValueError(f"Unexpected archive or score floor for {path['run']}")
        saved = read_predictions(source)
        if [image for image, _ in saved] != [row["id"] for row in rows]:
            raise ValueError("Prediction and annotation manifests differ")
        matched = events(rows, [boxes for _, boxes in saved])
        for condition, cutoff in (("frozen", float(path["cutoff"])), ("floor", SCORE_FLOOR)):
            result = summarize(matched, cutoff)
            classes = result["classes"]
            false = sum(entry["fp"] for entry in classes.values())
            if condition == "frozen":
                if false != int(path["fp"]) or sum(c["tp"] for c in classes.values()) != int(path["tp"]):
                    raise ValueError(f"Operating point differs from the published counts for {path['run']}")
            yield dict(run=path["run"], condition=condition, cutoff=cutoff, test_images=len(rows),
                       crazing_objects=classes["crazing"]["gt"], crazing_matches=classes["crazing"]["tp"],
                       all_class_false_boxes=false, predictions_sha256=quality["predictions_sha"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--output", type=Path, default=Path(".review/dense-crazing-cutoffs.csv"))
    args = parser.parse_args()
    table(args.output, score_floor_rows(args.data, args.artifacts))
    print(f"Saved {args.output}")
