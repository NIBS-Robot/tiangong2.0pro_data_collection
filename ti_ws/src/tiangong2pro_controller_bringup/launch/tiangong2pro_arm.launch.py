import os

import launch
import launch_ros.actions
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():
    ld = launch.LaunchDescription([
        launch.actions.DeclareLaunchArgument(name='debug', default_value='false'),
        launch.actions.DeclareLaunchArgument(name='marker_enable', default_value='false'),

        launch.actions.DeclareLaunchArgument(name='control_type', default_value='1'),
        launch.actions.DeclareLaunchArgument(name='time_compensate', default_value='false'),
        launch.actions.DeclareLaunchArgument(
            name='urdfFile',
            default_value=get_package_share_directory('tiangong2pro_urdf')
                          + '/urdf/tiangong2.0_pro_urdf.urdf'
        ),
        launch.actions.DeclareLaunchArgument(
            name='taskFile',
            default_value=get_package_share_directory('tiangong2pro_controller')
                          + '/config/tiangong2pro/task.info'
        ),
        launch.actions.DeclareLaunchArgument(
            name='taskCommandFile',
            default_value=get_package_share_directory('tiangong2pro_controller')
                          + '/config/tiangong2pro/motion.info'
        ),
        launch.actions.DeclareLaunchArgument(
            name='libFolder',
            default_value=get_package_share_directory('tiangong2pro_controller')
                          + '/auto_generated/tiangong2pro'
        ),
        launch.actions.IncludeLaunchDescription(
            launch.launch_description_sources.PythonLaunchDescriptionSource(
                os.path.join(get_package_share_directory(
                    'tiangong2pro_controller_bringup'), 'launch/include/robot.launch.py')
            ),
            launch_arguments={
                'debug': launch.substitutions.LaunchConfiguration('debug'),
                'marker_enable': launch.substitutions.LaunchConfiguration('marker_enable'),
                'control_type': launch.substitutions.LaunchConfiguration('control_type'),
                'urdfFile': launch.substitutions.LaunchConfiguration('urdfFile'),
                'taskFile': launch.substitutions.LaunchConfiguration('taskFile'),
                'taskCommandFile': launch.substitutions.LaunchConfiguration('taskCommandFile'),
                'libFolder': launch.substitutions.LaunchConfiguration('libFolder'),
                'time_compensate': launch.substitutions.LaunchConfiguration('time_compensate'),
            }.items()
        )
    ])
    return ld


if __name__ == '__main__':
    generate_launch_description()
