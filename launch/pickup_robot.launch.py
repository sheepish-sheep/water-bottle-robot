"""
Everything the bottle pickup needs on the REAL Stretch, in one launch (nothing moves):

    ros2 launch water_bottle_robot pickup_robot.launch.py [bottle_file:=bottle.yaml]

  - stretch_driver in position mode, WITH the odom TF (broadcast_odom_tf:=True: pickup_ros
    needs it, and it's off by default)
  - head D435i at 1280x720 (the default 424x240 makes a bottle ~10 px wide at 1.5 m)
  - gripper D405
  - base lidar (stretch_core rplidar.launch.py: /scan_filtered, parking checks its way is clear)
  - bottle_localizer with the bottle file (config/bottle.yaml): fuses both cameras into
    /bottle/state, and maps the obstacles around it

Then run the task in stages with scripts/robot_pickup.sh (see docs/real_demo.md).
Args: bottle_file, head_max_rate / gripper_max_rate (Hz caps, default 30), driver:=false (it's already running), cameras:=false / lidar:=false (same). Don't ALSO start
the camera launches by hand: two nodes on one camera fight over it and neither streams.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, GroupAction, IncludeLaunchDescription, TimerAction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration as LC
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def _include(pkg, name, args=None, condition=None):
    """Included in its OWN scope: launch arguments otherwise leak between includes. Both camera
    launches declare device_type, profiles etc., so unscoped, the D405 launch inherited the
    D435i's (device_type d435, camera name 'camera'): two nodes on the head camera, none on the
    gripper, and no head images (seen on the robot)."""
    path = os.path.join(get_package_share_directory(pkg), "launch", name)
    inc = IncludeLaunchDescription(PythonLaunchDescriptionSource(path), launch_arguments=(args or {}).items())
    return GroupAction([inc], scoped=True, condition=condition)


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("bottle_file", default_value="bottle.yaml",
                              description="bottle file: a name in the package's config/ or a path"),
        DeclareLaunchArgument("driver", default_value="true", description="start stretch_driver"),
        DeclareLaunchArgument("head_max_rate", default_value="30.0",
                              description="Hz cap for the head camera's detector (the camera gives 15)"),
        DeclareLaunchArgument("gripper_max_rate", default_value="30.0",
                              description="Hz cap for the gripper camera's detector (the camera gives 10)"),
        DeclareLaunchArgument("cameras", default_value="true", description="start the head and gripper cameras"),
        DeclareLaunchArgument("lidar", default_value="true",
                              description="start the base lidar (/scan_filtered: parking checks its way is clear)"),
        _include("stretch_core", "stretch_driver.launch.py", {"mode": "position", "broadcast_odom_tf": "True"},
                 IfCondition(LC("driver"))),
        _include("stretch_core", "d435i_high_resolution.launch.py", condition=IfCondition(LC("cameras"))),
        _include("stretch_core", "rplidar.launch.py", condition=IfCondition(LC("lidar"))),
        _include("stretch_core", "d405_basic.launch.py", {"camera_name": "gripper_camera", "device_type": "d405"},
                 IfCondition(LC("cameras"))),
        # after the driver: the localizer tracks in odom only if odom is in TF when it starts checking
        TimerAction(period=8.0, actions=[
            Node(package="water_bottle_robot", executable="bottle_localizer", name="bottle_localizer",
                 output="screen", parameters=[{"bottle_file": LC("bottle_file"),
                                               "head.max_rate": ParameterValue(LC("head_max_rate"), value_type=float),
                                               "gripper.max_rate": ParameterValue(LC("gripper_max_rate"),
                                                                                  value_type=float)}]),
        ]),
    ])
