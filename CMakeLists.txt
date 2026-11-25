cmake_minimum_required(VERSION 3.0.2)
project(open_ring_car)
find_package(catkin REQUIRED COMPONENTS rospy)
catkin_python_setup()
catkin_package()
catkin_install_python(PROGRAMS scripts/calibrate_linear.py scripts/calibrate_turn.py
  scripts/calibrate_min_turn.py scripts/run_route.py scripts/vision_worker.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION})
install(DIRECTORY config launch models tools DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION})
