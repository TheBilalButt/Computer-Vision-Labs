# Lab 14 / Finding ulcers under glare

**[Try the overlap simulator](explore.html)** · [Run the experiment](#reproduce) · [Explore the assessment questions](#three-design-decisions)

Can a detector separate two nearby targets while ignoring a bright reflection? This short CPU experiment uses synthetic grayscale scenes. The colors below show intensity. The bright spot on the right is simulated glare.

![Reference and predicted boxes, precision versus recall and the effect of the decision margin](benchmark.svg)

**0.458 AP at IoU 0.50** across 24 held-out synthetic frames with 48 targets. This is a teaching exercise with repeated layouts and simple shapes. It provides no evidence of clinical performance.

## Try it in a minute

Download [explore.html](explore.html) and open it locally. GitHub displays the source. No installation or network connection is needed.

1. Keep the separation at 35 pixels and the threshold at 0.50.
2. Predict what happens when you raise the threshold to 0.70.

<details><summary>Reveal the calculation</summary>

The intersection is 95 pixels wide and the union spans 165 pixels. IoU is 95/165 = 0.576. At 0.50 the lower-scoring box disappears. At 0.70 both survive. The simulator uses illustrative scores independent of the SVM.

</details>

## Reproduce

From this directory with Python 3.11, run

```sh
python -m pip install numpy matplotlib scikit-learn opencv-python
python benchmark.py
```

Seed 14 generates 50 training frames followed by 24 test frames. The script prints AP and regenerates the figure. Minor numerical differences are possible across libraries.

| Step | Design | What to watch |
|---|---|---|
| Sample | Target crops, background, partial targets and glare | Easy negatives can inflate apparent performance |
| Describe | Resize to 32 square pixels, combine HOG and an eight-neighbor LBP histogram | Fine boundaries can blur |
| Search | Linear SVM, 20 and 36 pixel windows, stride 6 | A small offset hurts tiny boxes most |
| Filter | Greedy NMS at 0.40 | Neighbors compete |
| Score | Match each reference once per frame at IoU >= 0.50 | Duplicate predictions count as false positives |

The lower left graph sweeps ranked detections. Recall uses all 48 references, including misses. AP sums precision weighted by recall gains. The lower right graph shows how the operating point changes. SVM margins are uncalibrated scores.

## Benchmark scope

Only the classical baseline was run. No annotated clinical dataset was supplied. CNN and transformer training, loss curves, three-way overlays, COCO mAP, small-object AP, false positives per image and timed FPS remain unmeasured. For a fair extension, split by patient, tune on validation frames and time all methods on identical hardware including preprocessing.

## Three design decisions

<details><summary>Why can NMS erase a real neighbor?</summary>

NMS compares predictions to each other. Two different targets can have overlapping boxes above the cutoff. DETR uses Hungarian assignment during training to pair each reference with one query. Unmatched queries learn the no-object class. Standard inference reads the predicted set without Hungarian matching or greedy NMS. Crowded targets can still be missed.

</details>

<details><summary>Why use a feature pyramid for tiny targets?</summary>

An image pyramid repeats feature extraction across resized inputs. Work grows with their total pixel count. An FPN shares a backbone and combines deep semantic features with finer spatial maps through lateral connections. Fine maps help localize small boundaries, although detail lost during early downsampling cannot always be recovered.

</details>

<details><summary>How would you balance missed targets and glare alarms?</summary>

On validation data, choose the highest sensitivity that meets a predefined false-alarm budget per frame. Check tiny targets and glare-heavy frames separately. Mine difficult glare negatives and tune focal loss weighting to reduce the influence of easy backgrounds. CIoU penalizes poor overlap, center displacement and aspect mismatch. It improves localization supervision but does not set the alarm threshold. Freeze the cutoff before independent evaluation.

</details>