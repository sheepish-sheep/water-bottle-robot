"""
Nav2 for SHORT local trips without a map: the "get near" navigation stage
(docs/navigation_stage.md). Around a table to a staging pose next to the bottle, from which
the pickup's smooth curve takes over; later the same for the water fountain.

    ros2 launch water_bottle_robot local_nav.launch.py [namespace:=local_nav] [scan_topic:=/scan_filtered]
    # goal: the NavigateToPose action /local_nav/navigate_to_pose, in the odom frame

Needs: odom -> base_link in TF (stretch_driver broadcast_odom_tf:=True), the bottle_localizer
running (its /bottle/obstacles grid), the driver in navigation mode while Nav2 drives
(pickup_ros switches it), and optionally the lidar's scan.

What runs (under the namespace, so it can sit next to the class's map-based Nav2,
parcs_stretch_nav2, whose nodes and /navigate_to_pose are un-namespaced):
  planner_server (Smac 2D), controller_server (Regulated Pure Pursuit in the Rotation Shim), behavior_server
  (wait only), bt_navigator (config/local_nav_bt.xml: replan at 1 Hz, recoveries only clear
  the costmaps and wait), and a lifecycle manager. cmd_vel goes to /stretch/cmd_vel.

Costmaps: both in odom, rolling windows (global 8 m, local 4 m), no static map. Layers:
  bottle_layer     nav2 StaticLayer subscribed to /bottle/obstacles: the head-depth grid the
                   localizer publishes (1 Hz, odom, an 8 m square around the odom origin). The
                   only sensor that sees table TOPS (the lidar sees legs; the mast would hit the
                   top). Humble's StaticLayer re-reads every new message and copies the map into
                   a rolling window (transformed into the costmap's frame). The publisher is
                   volatile, so map_subscribe_transient_local must be false (a transient-local
                   subscription doesn't match a volatile publisher: no data at all).
  obstacle_layer   the lidar (scan_topic; stretch_nav2's laser filter publishes /scan_filtered
                   on the robot, and the MuJoCo driver publishes /scan_filtered). scan_topic:=''
                   drops the layer.
  inflation_layer
Footprint: the local costmap (RPP's collision check) uses perception/occupancy.py FOOTPRINT
plus ARM_BOX (the travel pose's gripper, straight out to the right at ~0.85 m), + 2 cm, and its
bottle_layer reads /bottle/obstacles_high (things above 0.80 m), the same split as our own
planner: the gripper may pass over a table top but not into a counter or a person. Table tops
stay out of the base's way through the global plan (below) and the legs through the lidar. The global costmap plans with a 0.40 m circle around base_link (navigation/approach.py
NAV_RADIUS, the rectangle's farthest corner + 2 cm): Smac 2D plans for a point and only keeps
the inscribed radius clear, which for the rectangle (base_link near its front) is just 0.12 m
(kitchen_nav.launch.py's lesson). With 0.30 m (as kitchen_nav) the path hugged the table and
the base's rear corner swung over the table top while turning (sim).
Goal tolerance 0.15 m (at 0.10 the robot, following a path that arcs around the table, sometimes
passed the goal 11-12 cm off and orbited it), heading NOT enforced (see RPP's use_rotate_to_heading below): the
precise part is the final controller's job; pickup_ros.navigate_to turns to the heading itself.
"""
import os
import tempfile

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration as LC
from launch_ros.actions import Node

from water_bottle_robot.navigation.approach import NAV_RADIUS
from water_bottle_robot.perception.occupancy import ARM_BOX, FOOTPRINT

PAD = 0.02
X0, X1, Y0, Y1 = FOOTPRINT
A0, A1, B0, _ = ARM_BOX
# the base plus the gripper, straight out to the right at travel height (L-shaped)
FOOTPRINT_STR = "[" + ", ".join(f"[{x:.3f}, {y:.3f}]" for x, y in (
    (X1 + PAD, Y1 + PAD), (X1 + PAD, Y0 - PAD), (A1 + PAD, Y0 - PAD), (A1 + PAD, B0 - PAD),
    (A0 - PAD, B0 - PAD), (A0 - PAD, Y0 - PAD), (X0 - PAD, Y0 - PAD), (X0 - PAD, Y1 + PAD))) + "]"

NODES = ["controller_server", "planner_server", "behavior_server", "bt_navigator"]

# the Regulated Pure Pursuit settings that worked in the sim (kitchen_nav.launch.py), slower:
# these are short trips next to furniture
RPP = {
    "plugin": "nav2_regulated_pure_pursuit_controller::RegulatedPurePursuitController",
    "desired_linear_vel": 0.15,
    "lookahead_dist": 0.3,
    "min_lookahead_dist": 0.2,
    "max_lookahead_dist": 0.5,
    "lookahead_time": 1.5,
    "use_velocity_scaled_lookahead_dist": False,
    "rotate_to_heading_angular_vel": 0.6,
    # False: Humble's RPP turns to the goal heading once the PATH'S END is within the goal checker's
    # xy tolerance, but the checker measures to the GOAL (a few cm from the path's end, cell
    # centers). In the sim it stopped ~10-12 cm out and spun there forever, the checker wanting
    # 10 cm (3 of 5 runs; kitchen_nav.launch.py saw the same). So Nav2 only gets the robot NEAR,
    # heading not enforced (yaw_goal_tolerance 3.15); the caller turns in place if it needs to
    # (pickup_ros.navigate_to does, on a staging pose chosen clear for a full turn).
    "use_rotate_to_heading": False,
    "rotate_to_heading_min_angle": 0.785,
    "max_angular_accel": 3.2,
    "allow_reversing": False,
    "transform_tolerance": 0.3,
    "min_approach_linear_velocity": 0.05,
    "approach_velocity_scaling_dist": 0.5,
    "use_collision_detection": True,
    "max_allowed_time_to_collision_up_to_carrot": 1.0,
    "use_regulated_linear_velocity_scaling": True,
    "use_cost_regulated_linear_velocity_scaling": False,
    "regulated_linear_scaling_min_radius": 0.9,
    "regulated_linear_scaling_min_speed": 0.08,
    "max_robot_pose_search_dist": 10.0,
}


# RPP inside nav2's Rotation Shim: turn in place to the path first when it points > 45 deg away
# (the shim re-checks on every new path, i.e. every replan). Without it, RPP alone (with
# use_rotate_to_heading False, see above) started facing away from a path that wraps around the
# table and orbited the goal at ~1 m radius until the progress checker aborted (sim).
CONTROLLER = {
    **RPP,
    "plugin": "nav2_rotation_shim_controller::RotationShimController",
    "primary_controller": RPP["plugin"],
    "angular_dist_threshold": 0.785,
    "forward_sampling_distance": 0.5,
    "rotate_to_heading_angular_vel": 0.6,
    "max_angular_accel": 3.2,
    "simulate_ahead_time": 1.0,
}


def costmap(size, scan_topic, local):
    plugins = ["bottle_layer"] + (["obstacle_layer"] if scan_topic else []) + ["inflation_layer"]
    p = {
        "use_sim_time": False,
        "global_frame": "odom",
        "robot_base_frame": "base_link",
        "rolling_window": True,
        "width": int(size),
        "height": int(size),
        "resolution": 0.05,
        "update_frequency": 5.0 if local else 2.0,
        "publish_frequency": 2.0 if local else 1.0,
        "transform_tolerance": 0.5,
        "track_unknown_space": False,
        "always_send_full_costmap": True,
        "plugins": plugins,
        "bottle_layer": {
            "plugin": "nav2_costmap_2d::StaticLayer",
            # local: only things above 0.80 m (the gripper's footprint may pass over a table top,
            # not into a counter's side or a person); global: everything 6 cm-1.6 m high
            "map_topic": "/bottle/obstacles_high" if local else "/bottle/obstacles",
            "map_subscribe_transient_local": False,
            "subscribe_to_updates": False,
            "transform_tolerance": 0.5,
        },
        "inflation_layer": {
            "plugin": "nav2_costmap_2d::InflationLayer",
            "inflation_radius": 0.45 if local else 0.70,
            "cost_scaling_factor": 5.0 if local else 3.0,
        },
    }
    if scan_topic:
        p["obstacle_layer"] = {
            "plugin": "nav2_costmap_2d::ObstacleLayer",
            "observation_sources": "scan",
            "scan": {"topic": scan_topic, "data_type": "LaserScan", "marking": True, "clearing": True,
                     "max_obstacle_height": 2.0, "raytrace_max_range": 3.0, "obstacle_max_range": 2.5},
        }
    if local:
        p["footprint"] = FOOTPRINT_STR
        p["footprint_padding"] = 0.0
    else:
        p["robot_radius"] = NAV_RADIUS
    return p


def params(ns, scan_topic, bt_xml):
    """Parameters keyed by each node's FULL name (namespaced nodes don't match bare names)."""
    with open(os.path.join(get_package_share_directory("stretch_nav2"), "config", "nav2_params.yaml")) as f:
        stock = yaml.safe_load(f)
    pre = f"/{ns}" if ns else ""
    rp = lambda d: {"ros__parameters": d}  # noqa: E731
    bt = dict(stock["bt_navigator"]["ros__parameters"])
    bt.update({"use_sim_time": False, "global_frame": "odom", "robot_base_frame": "base_link", "odom_topic": "/odom",
               "default_nav_to_pose_bt_xml": bt_xml, "default_nav_through_poses_bt_xml": bt_xml,
               "transform_tolerance": 0.5})
    bt.pop("default_bt_xml_filename", None)
    return {
        f"{pre}/bt_navigator": rp(bt),
        f"{pre}/bt_navigator_navigate_to_pose_rclcpp_node": rp({"use_sim_time": False}),
        f"{pre}/bt_navigator_navigate_through_poses_rclcpp_node": rp({"use_sim_time": False}),
        f"{pre}/controller_server": rp({
            "use_sim_time": False,
            "odom_topic": "/odom",
            "controller_frequency": 10.0,
            "min_x_velocity_threshold": 0.001, "min_y_velocity_threshold": 0.5, "min_theta_velocity_threshold": 0.001,
            "failure_tolerance": 0.3,
            "progress_checker_plugin": "progress_checker",
            "goal_checker_plugins": ["general_goal_checker"],
            "controller_plugins": ["FollowPath"],
            "progress_checker": {"plugin": "nav2_controller::SimpleProgressChecker",
                                 "required_movement_radius": 0.3, "movement_time_allowance": 15.0},
            "general_goal_checker": {"plugin": "nav2_controller::SimpleGoalChecker", "stateful": True,
                                     "xy_goal_tolerance": 0.15, "yaw_goal_tolerance": 3.15},
            "FollowPath": CONTROLLER,
        }),
        f"{pre}/local_costmap/local_costmap": rp(costmap(4, scan_topic, local=True)),
        f"{pre}/global_costmap/global_costmap": rp(costmap(8, scan_topic, local=False)),
        f"{pre}/planner_server": rp({
            "use_sim_time": False,
            "expected_planner_frequency": 2.0,
            "planner_plugins": ["GridBased"],
            "GridBased": {"plugin": "nav2_smac_planner/SmacPlanner2D", "tolerance": 0.15, "downsample_costmap": False,
                          "allow_unknown": True, "max_iterations": 1000000, "max_on_approach_iterations": 1000,
                          "max_planning_time": 2.0, "cost_travel_multiplier": 2.0,
                          "use_final_approach_orientation": False,
                          "smoother": {"max_iterations": 1000, "w_smooth": 0.3, "w_data": 0.2, "tolerance": 1.0e-10}},
        }),
        f"{pre}/behavior_server": rp({
            "use_sim_time": False,
            "costmap_topic": "local_costmap/costmap_raw",
            "footprint_topic": "local_costmap/published_footprint",
            "cycle_frequency": 10.0,
            "behavior_plugins": ["wait"],
            "wait": {"plugin": "nav2_behaviors/Wait"},
            "global_frame": "odom",
            "robot_base_frame": "base_link",
            "transform_tolerance": 0.5,
        }),
        f"{pre}/lifecycle_manager_local_nav": rp({"use_sim_time": False, "autostart": True, "node_names": NODES,
                                                  "bond_timeout": 8.0}),
    }


def launch_setup(context):
    ns = LC("namespace").perform(context).strip("/")
    scan = LC("scan_topic").perform(context)
    bt_xml = os.path.join(get_package_share_directory("water_bottle_robot"), "config", "local_nav_bt.xml")
    out = tempfile.NamedTemporaryFile("w", prefix="local_nav_", suffix=".yaml", delete=False)
    yaml.safe_dump(params(ns, scan, bt_xml), out)
    out.close()
    remap = [("cmd_vel", "/stretch/cmd_vel")]
    common = dict(namespace=ns, output="screen", parameters=[out.name],
                  arguments=["--ros-args", "--log-level", LC("log_level")])
    return [
        Node(package="nav2_controller", executable="controller_server", name="controller_server",
             remappings=remap, **common),
        Node(package="nav2_planner", executable="planner_server", name="planner_server", **common),
        Node(package="nav2_behaviors", executable="behavior_server", name="behavior_server",
             remappings=remap, **common),
        Node(package="nav2_bt_navigator", executable="bt_navigator", name="bt_navigator", **common),
        Node(package="nav2_lifecycle_manager", executable="lifecycle_manager", name="lifecycle_manager_local_nav",
             **common),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("namespace", default_value="local_nav",
                              description="namespace of the Nav2 nodes and the action (/<ns>/navigate_to_pose)"),
        DeclareLaunchArgument("scan_topic", default_value="/scan_filtered",
                              description="lidar LaserScan for the obstacle layer ('' = no lidar layer)"),
        DeclareLaunchArgument("log_level", default_value="info"),
        OpaqueFunction(function=launch_setup),
    ])
