#!/usr/bin/env bash
# Run in a dedicated environment, from the checkout root.
set -eo pipefail
source scripts/jazzy/env.sh
mkdir -p results/deps
while read -r url revision; do
  dir=results/deps/$(basename "$url" .git)
  if [[ ! -e $dir ]]; then
    git init -q "$dir"
    git -C "$dir" fetch --depth 1 "$url" "$revision"
    git -C "$dir" checkout --detach FETCH_HEAD
  fi
  [[ $(git -C "$dir" rev-parse HEAD) == "$revision" && -z $(git -C "$dir" status --porcelain) ]] || exit 1
done < scripts/jazzy/sources.lock
archive=results/deps/mj.tar.gz
if [[ ! -f $archive ]]; then
  curl -fsSL --retry 2 -o "$archive" https://github.com/google-deepmind/mujoco/releases/download/3.12.0/mujoco-3.12.0-linux-x86_64.tar.gz
fi
echo "a9367911e6d5eaeade17c2197304687421c1fc932cdf7bcd4cb8cfaf0374dcb2  $archive" | sha256sum -c -
if [[ ! -d results/deps/mujoco-3.12.0 ]]; then
  tar -xzf "$archive" -C results/deps
fi
cmake -S results/deps/glfw -B build/glfw -DGLFW_BUILD_WAYLAND=OFF -DGLFW_BUILD_DOCS=OFF -DGLFW_BUILD_EXAMPLES=OFF -DGLFW_BUILD_TESTS=OFF -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DCMAKE_INSTALL_PREFIX="$PWD/results/prefix"
cmake --build build/glfw --target install
