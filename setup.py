from glob import glob

from setuptools import find_packages, setup

PKG = "water_bottle_robot"

setup(
    name=PKG,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + PKG]),
        ("share/" + PKG, ["package.xml"]),
        ("share/" + PKG + "/launch", glob("launch/*.launch.py")),
        ("share/" + PKG + "/config", glob("config/*.yaml") + glob("config/*.rviz") + glob("config/*.xml")),
    ],
    install_requires=["setuptools"],
    extras_require={"test": ["pytest"]},
    zip_safe=True,
    description="Stretch water-bottle robot",
    license="TODO: License declaration",
    entry_points={
        "console_scripts": [
            "bottle_profile = water_bottle_robot.bottle_profile:main",
            "bottle_watch = water_bottle_robot.tools.bottle_watch:main",
            "show_map = water_bottle_robot.tools.show_map:main",
            # manipulation: bottle handoff
            "handoff_sim = water_bottle_robot.manipulation.handoff_sim:main",
            "handoff_real = water_bottle_robot.manipulation.handoff_real:main",
            "handoff_real_check = water_bottle_robot.manipulation.handoff_real_check:main",
            "handoff_ros = water_bottle_robot.manipulation.handoff_ros:main",
            "table_pickup = water_bottle_robot.manipulation.table_pickup:main",
            # navigation
            "go_to_fountain = water_bottle_robot.navigation.go_to_fountain:main",
            "fountain_trip = water_bottle_robot.navigation.fountain_trip:main",
            "obstacle_avoidance = water_bottle_robot.reactive.obstacle_avoidance:main",
            # perception
            "offered_bottle_detector = water_bottle_robot.perception.offered_bottle_detector:main",
            "gripper_bottle_detector = water_bottle_robot.perception.gripper_bottle_detector:main",
            "bottle_localizer = water_bottle_robot.perception.bottle_localizer:main",
            "pickup_ros = water_bottle_robot.manipulation.pickup_ros:main",
            "fill_ros = water_bottle_robot.manipulation.fill_ros:main",
            "pickup_sim = water_bottle_robot.sim.pickup_sim:main",
            "export_detector = water_bottle_robot.tools.export_detector:main",
            "collect_bottle_data = water_bottle_robot.tools.collect_bottle_data:main",
            # sim test tools
            "nav_goal_test = water_bottle_robot.tools.nav_goal_test:main",
            "local_nav_test = water_bottle_robot.tools.local_nav_test:main",
            "local_nav_video = water_bottle_robot.tools.local_nav_video:main",
            "contact_replay = water_bottle_robot.tools.contact_replay:main",
        ],
    },
)
