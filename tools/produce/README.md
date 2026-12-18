# Scanned fruit and condition recognition

| Apple | Banana | Orange |
|---|---|---|
| ![Apple](../../docs/produce/apple.png) | ![Banana](../../docs/produce/banana.png) | ![Orange](../../docs/produce/orange.png) |

These are MuJoCo renders of the project tray. All three scenes use the original free joint, handle, bin and Panda geometry. The scan replaces the synthetic color patch, shroud and ellipsoid in a separate visual fixture. It has zero mass and no collision participation. The script compares inertia, mass, joint limits and home state with the input model. Keep the validated red/green policy on its original fixtures. These new images are outside that policy's training distribution.

## Reproduce

Use the [Jazzy Python environment](../../scripts/jazzy/README.md) with curl and a working EGL driver. Run independently of latency-sensitive ROS experiments. Choose new output directories when repeating.

```bash
python -m pip install --no-deps --target results/python trimesh==4.9.0
export PYTHONPATH="$PWD/results/python:$PYTHONPATH"
python tools/produce/prepare.py results/produce
MUJOCO_GL=egl python tools/produce/scene.py results/produce results/produce/view02
# Obtain the frozen MobileNetV3 weights if the earlier experiment has not run
test -f results/fruit/data/mobilenet_v3_small-047dcff4.pth || python tools/fruit_recognition/assets.py results/fruit/data
python tools/produce/quality.py results/produce results/fruit/data results/produce/view02 results/produce/model01
python -m unittest discover -s tools/produce
python -m mujoco.viewer --mjcf="$PWD/results/produce/view02/banana/scene.xml"
```

Open apple or orange by changing the directory name. The viewer is a standalone visual inspection. It does not activate ROS or command the arm. To render a different project fixture use `--source /absolute/path/to/scene-red.xml` with the scene generator. Keep XML together with its generated asset files and original project includes. Regenerate after moving the workspace.

## Sources and changes

* [Poly Haven Food Apple 01](https://polyhaven.com/a/food_apple_01) and [Bananas](https://polyhaven.com/a/bananas), [CC0](https://polyhaven.com/license). The importer selects one banana, reorients and scales each mesh, preserves UVs, and exports OBJ and base-color PNG for MuJoCo.
* Orange from the [YCB Object and Model Set](https://www.ycbbenchmarks.com/), distributed by [AI Habitat](https://huggingface.co/datasets/ai-habitat/ycb/tree/29be64fdd95b4881f244152ad653058e0a48c28f/meshes/017_orange/google_16k) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The original GLB is converted and resized as above. Orange render attribution applies here and to the preview in docs.
* [Leftin, Fruit Ripeness, version 2](https://www.kaggle.com/datasets/leftin/fruit-ripeness-unripe-ripe-and-rotten), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The script uses verified byte ranges, one archive tree, nine folders, 64 training and 20 test files per folder. Retain attribution and the same license for adapted photos. Training images and weights are not included. The dataset uses unripe, fresh and rotten folder names. Raw means unripe and ripe means the dataset's fresh category. This is a visual proxy, with no measured biochemical maturity.

## Results and limitations

A frozen MobileNetV3 Small encoder and nine-output ridge classifier use 432 training and 144 temperature-calibration images. The head and inputs are hashed before loading 180 test images. The fixed subset has 756 unique file hashes. Source folders include augmentations and lack trustworthy capture and instance IDs. The source split is exploratory and cannot certify independence of fruit instances.

On those photos the model got 170/180 fruit types, 177/180 conditions and 167/180 joint labels correct. At 0.8 confidence it accepted 148 and got five of those wrong. Joint expected calibration error was 0.0275. Inspect the confusion matrix in model01/report.json. These scores apply only to the sampled photos.

The three scans each represent a single appearance. Three diagnostic viewpoints per scan yielded 6/9 correct top-ranked fruit types and only 2/9 proposals above threshold. There is no condition ground truth for the meshes. No physical pickup or condition-to-bin mapping is authorized by this experiment. Additional labeled scans for each state and calibrated wrist viewpoints are needed before condition-based sorting.
