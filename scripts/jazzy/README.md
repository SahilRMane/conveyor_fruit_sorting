# Linux x86-64 RoboStack build

Run from the checkout root. An alternative to the system ROS setup, based on the Ubuntu 26.04 NVIDIA desktop build. Use a new terminal with micromamba, Git, curl, a working C++ build host and native X11 development headers. Do not mix ROS installations. The explicit lock records the conda packages of the tested Python 3.12 prefix. Python additions are separate. The original build used a preexisting prefix. Creation from this exported lock still needs clean-machine verification.

```bash
eval "$(micromamba shell hook --shell bash)"
micromamba create -y -n fruit-jazzy -f scripts/jazzy/linux-64.lock
micromamba activate fruit-jazzy
source scripts/jazzy/env.sh
python -m ensurepip
python -m pip install numpy==2.2.6 scipy==1.18.1 pillow==13.0.0 matplotlib==3.10.8 mujoco==3.17.0 torch==2.15.0 torchvision==0.29.2
bash scripts/jazzy/bootstrap.sh
bash scripts/jazzy/build.sh
source scripts/jazzy/run-env.sh
bash scripts/jazzy/fixtures.sh
python -m unittest discover -s tests -v
for folder in tools/M4D-seeded-batch-v2 tools/M5* tools/control_comparison tools/fruit_recognition; do
  python -m unittest discover -s "$folder" || break
done
```

The Python MuJoCo wheel is separate from the C++ simulation runtime pinned at 3.12.0. The expected build summary is 15 packages finished. Use a dedicated checkout. Generated dependency sources, GLFW and logs live under results, build, install and log. Keep the environment path unchanged during evaluation. In each later terminal activate fruit-jazzy and source scripts/jazzy/run-env.sh. Rebuild copied sources after edits. Use [the live guide](../../docs/CONTROL_COMPARISON.md) from section 3 only after passing the tests.
