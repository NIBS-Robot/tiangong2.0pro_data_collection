"""Hardware and slow analytical arm tracking. Hardware starts disarmed."""
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource


def include(package, filename, **kwargs):
    path = Path(get_package_share_directory(package)) / 'launch' / filename
    return IncludeLaunchDescription(PythonLaunchDescriptionSource(str(path)),
                                    launch_arguments=kwargs.items())


def generate_launch_description():
    config = Path(__file__).with_name('real_arms.yaml')
    return LaunchDescription([
        include('tiangong2pro_urdf', 'real_robot.launch.py'),
        include('tiangong2pro_differential_ik', 'tiangong2pro_differential_ik.launch.py',
                solver='analytical', publish_enabled='true', controlConfig=str(config)),
    ])
