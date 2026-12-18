# Offline fruit proposals

[Mihai Oltean, Fruits-360](https://github.com/fruits-360/fruits-360-100x100/tree/4a3e02797b3c954df5e694d521017fb6d0191152) provides the source photographs under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The downloaded data and any adapted images retain that license. No photos or model weights are distributed here. The script selects 16 images per folder, checks Git blob identities, resizes to 224 square, normalizes RGB and masks 0, 35 or 65 left columns of the original 100. Use the same attribution and license for any shared masked images. The separate [MobileNetV3 Small weights](https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth) are verified before loading.

From the repository root in the Python environment described in [the guide](../../docs/CONTROL_COMPARISON.md) run each evaluation separately. A failed gate returns exit 1 and retains its report.

```bash
F=tools/fruit_recognition
python -m unittest discover -s "$F"
python "$F/assets.py" results/fruit/data
python "$F/evaluate.py" results/fruit/data results/fruit/run01
python "$F/assets.py" --confirm results/fruit/confirm
python "$F/evaluate.py" results/fruit/confirm results/fruit/run02
python "$F/assets.py" --grape results/fruit/grape
python "$F/evaluate.py" results/fruit/grape results/fruit/run03
```

The encoder is frozen. Two normalized class centroids use six training groups. Four calibration groups select temperature and the rejection threshold. The first experiment uses maximum similarity. The second uses a margin on fresh test folders. The third applies the margin to apple versus grape as an exploratory task. Each evaluation holds out two known and two unknown folders. Within-folder frames are correlated. Folder identity is a proxy for instance identity, with no independent physical scene metadata. Pairs of sampled frames emulate one extra view with synthetic timestamps. Only the original single-view policy makes proposals. There is no physical command path.

| Experiment | Known top-1 | Accepted known | Rejected unknown | CPU p95 ms | Correct proposals after policy | Unknown passes |
|---|---:|---:|---:|---:|---:|---:|
| Apple/banana | 32/32 | 2/32 | 32/32 | 5.80 | 2/32 | 32/32 |
| Apple/banana confirmation | 30/32 | 0/32 | 17/32 | 4.69 | 0/32 | 17/32 |
| Apple/grape | 28/32 | 10/32 | 28/32 | 6.57 | 12/32 | 10/32 |

All failed. The first classifier ranked known images correctly but the similarity cutoff discarded most of them. At 35% and 65% cover it accepted none. Margin calibration also transferred poorly. The grape experiment rejected only 31.25% of unknowns at 65% cover. Keep these results diagnostic. For a new evaluation collect independent object and scene IDs and multiple genuine views with varied backgrounds. Fit rejection on diverse calibration negatives. Do not select thresholds on these test groups.
