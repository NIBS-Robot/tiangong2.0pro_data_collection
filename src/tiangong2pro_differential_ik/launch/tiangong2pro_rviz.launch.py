import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import Command, FindExecutable, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    urdf_file = os.path.join(
        get_package_share_directory('tiangong2pro_urdf'),
        'urdf',
        'tiangong2.0_pro_urdf.urdf',
    )
    rviz_config = os.path.join(
        get_package_share_directory('tiangong2pro_differential_ik'),
        'rviz',
        'tiangong2pro_control.rviz',
    )
    arbitration_config = os.path.join(
        get_package_share_directory('astrabot_arbitration'),
        'config',
        'config.json',
    )
    config_dir = os.path.join(
        get_package_share_directory('tiangong2pro_differential_ik'),
        'config',
    )

    robot_description = ParameterValue(
        Command([PathJoinSubstitution([FindExecutable(name='xacro')]), ' ', urdf_file]),
        value_type=str,
    )

    return LaunchDescription([
        DeclareLaunchArgument('solver', default_value='lqr', choices=['lqr', 'analytical']),
        DeclareLaunchArgument('urdfFile', default_value=urdf_file),
        DeclareLaunchArgument('rvizConfig', default_value=rviz_config),
        DeclareLaunchArgument('controlConfig', default_value=os.path.join(config_dir, 'rviz_lqr.yaml')),
        Node(
            package='astrabot_arbitration',
            executable='astrabot_arbitration_node',
            name='astrabot_arbitration',
            parameters=[{'configPath': arbitration_config}],
            output='screen',
        ),
        Node(
            package='tiangong2pro_differential_ik',
            executable='tiangong2pro_rviz_playground_node',
            name='tiangong2pro_rviz_playground',
            output='screen',
        ),
        Node(
            package='robot_state_publisher',
            executable='robot_state_publisher',
            parameters=[{'robot_description': robot_description}],
            output='screen',
        ),
        Node(
            package='tiangong2pro_differential_ik',
            executable='tiangong2pro_differential_ik_node',
            name='tiangong2pro_differential_ik',
            output='screen',
            parameters=[
                os.path.join(config_dir, 'differential_ik.yaml'),
                LaunchConfiguration('controlConfig'),
                {'solver': LaunchConfiguration('solver')},
                {'urdfFile': LaunchConfiguration('urdfFile')},
                {'publish_enabled': True},
            ],
        ),
        Node(
            package='rviz2',
            executable='rviz2',
            name='rviz2',
            arguments=['-d', LaunchConfiguration('rvizConfig')],
            output='screen',
        ),
    ])
