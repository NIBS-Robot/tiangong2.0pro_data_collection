import os
from launch.substitutions import LaunchConfiguration

import launch
import launch_ros.actions
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():
    ld = launch.LaunchDescription([
        launch.actions.DeclareLaunchArgument(
            name='rvizconfig',
            default_value=get_package_share_directory('tiangong2pro_controller_bringup') + "/rviz/tiangong2pro.rviz"
        ),
        launch.actions.DeclareLaunchArgument(name='debug',default_value='false'),
        launch.actions.DeclareLaunchArgument(name='marker_enable',default_value='false'),
        launch.actions.DeclareLaunchArgument(name='server_enable',default_value='false'),
        launch.actions.DeclareLaunchArgument(name='taskFile',default_value=''),
        launch.actions.DeclareLaunchArgument(name='urdfFile',default_value=''),
        launch.actions.DeclareLaunchArgument(name='taskCommandFile',default_value=''),
        launch.actions.DeclareLaunchArgument(name='libFolder',default_value=''),
        launch.actions.DeclareLaunchArgument(name='configPath',default_value=''),
        launch.actions.IncludeLaunchDescription(
            launch.launch_description_sources.PythonLaunchDescriptionSource(
                os.path.join(get_package_share_directory(
                    'tiangong2pro_controller_bringup'), 'launch/include/visualize.launch.py')
            ),
            launch_arguments={
                'urdfFile': LaunchConfiguration('urdfFile'),
                'debug':  LaunchConfiguration('debug'),
                'rvizconfig': LaunchConfiguration('rvizconfig')
            }.items()
        ),

        launch_ros.actions.Node(
            package='tiangong2pro_controller_bringup',
            executable='tiangong2pro_mpc_node',
            name='tiangong2pro_mpc',
            prefix="",
            output='screen',
            parameters=[
                { 'taskFile': launch.substitutions.LaunchConfiguration('taskFile') },
                { 'urdfFile': launch.substitutions.LaunchConfiguration('urdfFile') },
                { 'libFolder': launch.substitutions.LaunchConfiguration('libFolder')}
            ]
        ),
        launch_ros.actions.Node(
            package='tiangong2pro_controller_bringup',
            executable='tiangong2pro_mrt_node',
            name='tiangong2pro_mrt',
            prefix="",
            output='screen',
            parameters=[
                { 'taskFile': launch.substitutions.LaunchConfiguration('taskFile') },
                { 'urdfFile': launch.substitutions.LaunchConfiguration('urdfFile') },
                { 'libFolder': launch.substitutions.LaunchConfiguration('libFolder')},
                { 'visualize': launch.substitutions.LaunchConfiguration('debug')},
                {'control_type': launch.substitutions.LaunchConfiguration('control_type'),},
                {'time_compensate': launch.substitutions.LaunchConfiguration('time_compensate'),}
            ]
        ),
        launch_ros.actions.Node(
            package='tiangong2pro_controller_bringup',
            executable='tiangong2pro_marker_node',
            name='tiangong2pro_marker',
            prefix="",
            output='screen',
            condition=launch.conditions.IfCondition(LaunchConfiguration("marker_enable")),
            parameters=[]
        ),
        launch_ros.actions.Node(
            package='tiangong2pro_controller_bringup',
            executable='tiangong2pro_move_server_node',
            name='tiangong2pro_move_server',
            output='screen',
            condition=launch.conditions.IfCondition(LaunchConfiguration("server_enable")),
            parameters=[]
        ),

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
        # launch_ros.actions.Node(
        #     package='tiangong2pro_controller_bringup',
        #     executable='tiangong2pro_task_command_node',
        #     name='tiangong2pro_task_command',
        #     output='screen',
        #     prefix="xterm -e",
        #     # prefix="",
        #     parameters=[
        #         { 'taskFile': launch.substitutions.LaunchConfiguration('taskFile') },
        #         { 'urdfFile': launch.substitutions.LaunchConfiguration('urdfFile') },
        #         { 'taskCommandFile': launch.substitutions.LaunchConfiguration('taskCommandFile') }
        #     ]
        # )
    ])
    return ld


if __name__ == '__main__':
    generate_launch_description()
