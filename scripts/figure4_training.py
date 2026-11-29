"""Plot reported training losses for A and E and validation mAP for all 15 runs."""

import argparse
import csv
from io import BytesIO
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import matplotlib
import numpy as np
import pymupdf

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from steel.figures import curves

OUTPUT = ROOT / "docs/figures/training-a-e-and-validation.pdf"
SEED_STYLES = ("-", "--", ":")


def read_loss(model, seed):
    path = ROOT / "artifacts/runs" / f"{model}{seed}" / "epochs.csv"
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    epochs = np.array([int(row["epoch"]) for row in rows])
    if not np.array_equal(epochs, np.arange(1, 201)):
        raise ValueError(f"Expected epochs 1 through 200 in {path}")
    box_term = "l1_loss" if model == "A" else "dfl_loss"
    losses = np.array([sum(float(row[key]) for key in ("box_loss", "cls_loss", box_term))
                       for row in rows])
    return epochs, losses


def training_panel(width, height):
    figure = plt.figure(figsize=(width / 72, height / 72))
    ax = figure.add_axes((0.125, 0.134, 0.85, 0.738))
    ax.set(xlim=(-6, 205), ylim=(0, 16.6), xticks=(0, 50, 100, 150, 200),
           yticks=(0, 4, 8, 12, 16), xlabel="Training epoch", ylabel="Reported loss (sum)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dedede", linewidth=0.6)
    ax.set_title("Training loss for A and E", loc="left", pad=7, fontsize=13, fontweight="bold")

    # Model colors and seed line styles match the original right panel.
    for model, color, label, label_y in (
        ("A", "#28698c", "A · YOLO26n\nOne-to-one loss only", 3.3),
        ("E", "#277856", "E · YOLOv10n\nBoth heads summed", 9.4),
    ):
        for seed, style in enumerate(SEED_STYLES):
            epochs, losses = read_loss(model, seed)
            ax.plot(epochs, losses, color=color, linestyle=style, linewidth=1.15, alpha=0.85)
            if seed == 0:
                anchor = (epochs[89], losses[89])
        ax.annotate(label, xy=anchor, xytext=(111, label_y), color=color,
                    ha="left", va="center", fontsize=10.5, linespacing=1.1,
                    arrowprops={"arrowstyle": "-", "color": color, "linewidth": 0.85})

    handles = [Line2D([], [], color="#414141", linestyle=style, label=f"Seed {seed}")
               for seed, style in enumerate(SEED_STYLES)]
    ax.legend(handles=handles, loc="upper right", frameon=False, ncol=3, fontsize=9,
              handlelength=1.65, handletextpad=0.4, columnspacing=0.8)
    with BytesIO() as stream:
        figure.savefig(stream, format="pdf", metadata={"CreationDate": None})
        plt.close(figure)
        return stream.getvalue()


def main(output):
    # Rebuild the validation panel from the archived epoch logs at the original plot settings.
    with TemporaryDirectory() as temp_dir:
        temp = Path(temp_dir)
        with plt.rc_context({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42}):
            curves(ROOT / "artifacts", temp, "ABCDE", (0, 1, 2))
        reference = (temp / "training_curves.pdf").read_bytes()

    with pymupdf.open(stream=reference, filetype="pdf") as original, pymupdf.open() as result:
        bounds = original[0].rect
        left = pymupdf.Rect(0, 0, bounds.width / 2, bounds.height)
        right = pymupdf.Rect(left.x1, 0, bounds.width, bounds.height)
        page = result.new_page(width=bounds.width, height=bounds.height)
        # Clip the existing vector graphic so its validation axes, legend and 15 curves stay exact.
        page.show_pdf_page(right, original, 0, clip=right)
        with plt.rc_context({"font.size": 10, "pdf.fonttype": 42}):
            panel = training_panel(left.width, left.height)
        with pymupdf.open(stream=panel, filetype="pdf") as rendered:
            page.show_pdf_page(left, rendered, 0)
        result.set_metadata({"title": "Training loss for A and E and validation mAP for A–E"})
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(result.tobytes(garbage=4, deflate=True, no_new_id=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    main(parser.parse_args().output)
