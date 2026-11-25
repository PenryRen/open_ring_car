from setuptools import setup
from catkin_pkg.python_setup import generate_distutils_setup

# referee 与 perception 都不依赖 ROS，作为子包随 open_ring_car 一起安装。
setup(**generate_distutils_setup(
    packages=['open_ring_car', 'open_ring_car.referee',
              'open_ring_car.perception'],
    package_dir={'': 'src'}))
