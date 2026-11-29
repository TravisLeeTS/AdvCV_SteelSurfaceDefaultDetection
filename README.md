# CPU Speed and Defect Recall in YOLO Steel Surface Inspection

**Project contributors** · [Lee Ting Sen](https://github.com/TravisLeeTS) and [Khalifa Alshamsi](https://github.com/Khalifa-AI) · MLR 512, Advanced Computer Vision · American University of Sharjah

**[Read the submitted report (PDF)](paper/MLR512-IEEE-manuscript-10pp.pdf)** · [Overleaf source (ZIP)](paper/MLR512-IEEE-manuscript-10pp-overleaf.zip) · [Results, figures and ablations](docs/results.md)

We compare four YOLO families for six steel surface defects on NEU-DET. We measure which defects they detect at the same validation false-alarm budget and how long each detector takes on four CPU cores.

## Run CPU inference

Use PowerShell on 64-bit Windows with Git, Python 3.12 and four available physical CPU cores. The repository includes 21 trained checkpoints, 84 static OpenVINO graphs and five test images. The example below runs entirely on CPU.

~~~powershell
git clone --depth 1 https://github.com/TravisLeeTS/AdvCV_SteelSurfaceDefaultDetection.git
cd AdvCV_SteelSurfaceDefaultDetection
py -3.12 -m venv .venv
$py = (Resolve-Path .\.venv\Scripts\python.exe).Path
& $py -m pip install -r cpu_study/requirements.txt
& $py review.py unpack
~~~

In the same PowerShell window, run YOLO26n with partial convolution (model B, seed 0) on the bundled image `crazing_201`. Each pass uses the dense head and the cutoff fitted for that input size.

~~~powershell
foreach ($side in 320,480) {
    & $py -m cpu_study.review replay --family B --seed 0 --head dense --side $side --policy global --image crazing_201 --save ".review/B0-$side.png"
}
~~~

**Expected output** is `Matched 0/2 annotated objects` at 320 pixels and `Matched 1/2 annotated objects` at 480. The program checks the live boxes against the archived predictions. Open `.review/B0-320.png` and `.review/B0-480.png` to see the labels beside the model output. [See the two sizes side by side](docs/figures/crazing-201-dense-size.png)

## Start training

From the same checkout, install the 1,800 images and train stock YOLO26n (A), seed 0, for one epoch. The first run downloads the original NEU-DET archive and the COCO initialization weights and checks their SHA-256 hashes.

~~~powershell
& $py review.py images
& $py -m steel train --data data --artifacts .review/train-cpu --models A --seeds 0 --epochs 1 --device cpu
~~~

At the end of the epoch the trainer prints validation mAP50–95 and writes `epochs.csv` and `best.pt` to `.review/train-cpu/runs/A0/`. On a CUDA-capable laptop, use `--device cuda --artifacts .review/train-gpu` for the same one-epoch demonstration. The trainer recognizes a completed run, so use a fresh output directory when demonstrating a new start.

To prepare for an offline presentation, run the setup and one training epoch once while online. Subsequent runs reuse the downloaded images and starting weights. If you already have the publisher’s archive, install it with `& $py review.py images --zip "C:\path\to\NEU-DET.zip"`.

The paper used 200 epochs. To reproduce the stock A0 training schedule on a CUDA-capable GPU, run the following. The paired ablation uses A (stock), B (PConv), C (learned fusion), D (both) and E (YOLOv10n), each with seeds 0, 1 and 2. [Training protocol](protocol.json)

~~~powershell
& $py -m steel train --data data --artifacts .review/full-training --models A --seeds 0 --epochs 200 --device cuda
~~~

## Run the viewer or verify the results

| Task | PowerShell command from the repository root |
| --- | --- |
| Browse the test set after installing the full images | `& $py -m steel demo --split test --seeds 0 --image-id inclusion_11 --side 480 --head one` |
| Run the stock one-to-one detector on a bundled image | `& $py review.py replay` |
| Rebuild the primary tables and verify archived CPU timings and thresholds | `& $py review.py verify` |
| Run the unit tests | `& $py -m unittest discover -s tests` |

The interactive viewer uses the original shared cutoff. The two-size replay above uses a separate validation-fitted cutoff at each size. [Full reproduction guide](cpu_study/README.md) · [Trained A–E checkpoints](artifacts/runs) · [YOLOv8n and YOLOv5s checkpoints](artifacts/cpu-extension/runs)

## Find a function

| Task | Implementation |
| --- | --- |
| Prepare the dataset and augment images and boxes together | [`prepare_data`](steel/data.py#L239) · [`augment`](steel/geometry.py#L40) |
| Inspect the A–D ablation | [`PartialConv`](steel/models.py#L13) · [`FusionConcat`](steel/models.py#L25) · [`build`](steel/models.py#L83) |
| Follow a training run from initialization to the optimizer step | [`fit`](steel/train.py#L125) · [Epoch loop](steel/train.py#L219) · [Weight update](steel/train.py#L247) |
| Inspect one-to-one and dense output handling | [`SelectedHead.forward`](steel/models.py#L157) · [Class-wise NMS](steel/post.py#L28) |
| Run one live forward pass and inspect the final boxes | [`replay`](cpu_study/review.py#L131) · [`pipeline`](cpu_study/benchmark.py#L73) · [`finish`](steel/post.py#L41) |
| Match detections to labels and fit the validation cutoff | [`match_image`](steel/metrics.py#L20) · [`select_budgets`](cpu_study/head_calibration.py#L81) |
| Measure CPU latency from preprocessing to final boxes | [`timing_session`](steel/bench.py#L174) |
