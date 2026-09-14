import os
import sys

import launch
import launch_ros.actions
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():
    ld = launch.LaunchDescription([

        launch.actions.DeclareLaunchArgument(
            name='configPath',
            default_value=get_package_share_directory('astrabot_arbitration') + '/config/config.json'
            ),

        launch_ros.actions.Node(
            package='astrabot_arbitration',
            executable='astrabot_arbitration_node',
            name='astrabot_arbitration',
            prefix="",
            output='screen',
            parameters=[
                { 'configPath': launch.substitutions.LaunchConfiguration('configPath')}
            ]
        ),
    ])
    return ld


if __name__ == '__main__':
    generate_launch_description()