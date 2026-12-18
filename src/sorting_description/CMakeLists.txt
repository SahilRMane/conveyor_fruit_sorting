cmake_minimum_required(VERSION 3.8)
project(sorting_description)

find_package(ament_cmake REQUIRED)

install(
  DIRECTORY
    urdf
    mujoco
    config
    launch
  DESTINATION share/${PROJECT_NAME}
)

ament_package()