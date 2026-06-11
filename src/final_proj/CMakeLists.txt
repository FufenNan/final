cmake_minimum_required(VERSION 3.0.2)
project(final_proj)

find_package(catkin REQUIRED COMPONENTS
  geometry_msgs
  nav_msgs
  rospy
  sensor_msgs
  std_msgs
  tf
  tf2_ros
  visualization_msgs
)

catkin_package()

catkin_install_python(PROGRAMS
  scripts/final_project_manager.py
  scripts/Motion_Planner.py
  scripts/RRT_node.py
  scripts/collect_mpc_data_empty_world.py
  scripts/mpc_reference_generator.py
  scripts/mpc_tracking_controller.py
  scripts/nn_controller.py
  scripts/pidcontroller.py
  scripts/train_nn_from_mpc_csv.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(DIRECTORY launch/
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}/launch
)

install(DIRECTORY maps/
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}/maps
)
