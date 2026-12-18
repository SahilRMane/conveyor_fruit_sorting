set -e
source scripts/jazzy/env.sh
d=$PWD/results/deps
colcon --log-base log/pixi build --build-base build/pixi --install-base install/pixi --executor parallel --parallel-workers 3 --continue-on-error --base-paths src "$d"/{rosidl_core/rosidl_core_generators,rosidl_defaults/rosidl_default_generators,ros2_control_cmake,ros2_control/transmission_interface,ros2_controllers/force_torque_sensor_broadcaster,mujoco_vendor,mujoco_ros2_control/mujoco_ros2_control{,_plugins,_msgs}} "$@" --cmake-args -DBUILD_TESTING=OFF -DFETCHCONTENT_SOURCE_DIR_MUJOCO_BINARY="$d/mujoco-3.12.0" -DFETCHCONTENT_SOURCE_DIR_LODEPNG="$d/lodepng" -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DCMAKE_CXX_FLAGS="-O1 -g0" -DCMAKE_C_FLAGS="-O1 -g0"
