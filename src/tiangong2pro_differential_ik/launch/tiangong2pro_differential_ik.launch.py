import os

import launch
import launch_ros.actions
from ament_index_python.packages import get_package_share_directory
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    config_file = os.path.join(
        get_package_share_directory('tiangong2pro_differential_ik'),
        'config',
        'differential_ik.yaml',
    )
    return launch.LaunchDescription([
        launch.actions.DeclareLaunchArgument('solver', default_value='lqr', choices=['lqr', 'analytical']),
        launch.actions.DeclareLaunchArgument(
            name='urdfFile',
            default_value=get_package_share_directory('tiangong2pro_urdf')
                          + '/urdf/tiangong2.0_pro_urdf.urdf'
        ),
        launch.actions.DeclareLaunchArgument(name='publish_enabled', default_value='false'),
        launch.actions.DeclareLaunchArgument(
            name='configPath',
            default_value=get_package_share_directory('astrabot_arbitration')
                          + '/config/config.json'
        ),
        launch.actions.DeclareLaunchArgument(
            name='controlConfig',
            default_value=config_file,
        ),
        launch_ros.actions.Node(
            package='tiangong2pro_differential_ik',
            executable='tiangong2pro_differential_ik_node',
            name='tiangong2pro_differential_ik',
            output='screen',
            parameters=[
                launch.substitutions.LaunchConfiguration('controlConfig'),
                {'solver': launch.substitutions.LaunchConfiguration('solver')},
                {'urdfFile': launch.substitutions.LaunchConfiguration('urdfFile')},
                {
                    'publish_enabled': ParameterValue(
                        launch.substitutions.LaunchConfiguration('publish_enabled'),
                        value_type=bool,
                    )
                },
            ]
        ),
        launch_ros.actions.Node(
            package='astrabot_arbitration',
            executable='astrabot_arbitration_node',
            name='astrabot_arbitration',
            output='screen',
            parameters=[
                {'configPath': launch.substitutions.LaunchConfiguration('configPath')}
            ]
        ),
    ])


if __name__ == '__main__':
    generate_launch_description()
