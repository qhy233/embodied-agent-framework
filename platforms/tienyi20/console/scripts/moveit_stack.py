"""Start installed Tianyi2 hardware/state and formal MoveIt launch descriptions.

Hardware mode is configured in startup.json. Simulation validation uses a separate
copy of that file plus an isolated ROS_DOMAIN_ID, never a real robot domain.
"""
import json
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription, LaunchService
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node

ROOT = Path(__file__).resolve().parents[1]


def main():
    settings = json.loads((ROOT/'startup.json').read_text())['moveit']
    share = Path(get_package_share_directory('tianyi2_bringup'))/'launch'
    hardware = IncludeLaunchDescription(PythonLaunchDescriptionSource(str(share/'tianyi2.launch.py')),
        launch_arguments={'hardware':settings['hardware'], 'gui':'false',
                          'auto':str(settings['auto_activate']).lower(), 'lite_planner':'false'}.items())
    planning = IncludeLaunchDescription(PythonLaunchDescriptionSource(str(share/'tianyi2_moveit.launch.py')),
        launch_arguments={'gui':'false','enable_demo':'true','enable_octomap':'false',
                          'enable_point_cloud_filter':'false','enable_octomap_checker':'false',
                          'enable_safe_padding':'false'}.items())
    service = LaunchService()
    body_controllers = Node(package='controller_manager',executable='spawner',
        arguments=['--inactive','moveit_head_controller','moveit_trunk_controller'],output='screen')
    service.include_launch_description(LaunchDescription([hardware,planning,body_controllers]))
    return service.run()


if __name__=='__main__':
    raise SystemExit(main())
