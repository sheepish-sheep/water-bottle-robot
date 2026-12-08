"""
Real-robot settings shared by every task on the Stretch (pickup, handoff; ROS and stretch_body).
One place, so the pickup and the handoff can't drift apart. Simulator values stay in the
dataclasses (handoff_controller.Limits); these replace them on the real robot.
"""
import dataclasses

# Gripper close target, in stretch pct: 0 = fingertips just touching, -100 = hardest squeeze.
# -80 crushed the bottle: on 2026-12-05 the fingers met it at ~0.6 rad and the motor drove on to
# -0.28 rad (where it stops on nothing) at effort ~-73. Once holding, the driver backs off to
# ~-12 and the lift still held, so a light squeeze is enough.
CLOSE_PCT = -20.0

# pickup_ros --grasp-check gripper: closed and the fingers stopped above this (pct) = holding.
# From the same run: the fingers meet the bottle at ~0.6 rad (~160 pct); empty, they close to the
# -20 target. 50 (~0.19 rad) is between, with room for the bottle squashing a little.
GRIPPER_HOLDING_PCT = 50.0

# Gripper open target for the ROS driver (pct). Past the joint's limit: the driver clamps it, so
# this means "fully open". (stretch_body knows the limit itself.)
OPEN_PCT = 1000.0

# Tug detection (hand the bottle over when the person pulls on it). Arm effort is effort_pct on the
# robot, not N as in the sim. The robot's still-arm effort jitters ~2 pct (std 2.2 measured), only
# ~4x smaller than a gentle pull (-8.8), so "settled" is < 3, the pull is averaged over 0.5 s, and
# the noise is measured for 1 s. The threshold itself is set from that noise every time
# (handoff_controller.give_bottle); TUG_FORCE is only its floor. Checked in test/test_handoff_real.py.
TUG_FORCE = 3.0
TUG = dict(tug_quiet=3.0, tug_hold=0.5, tug_noise_window=1.0)


def real_robot_limits(lim, tug_force=TUG_FORCE):
    """`lim` (a handoff_controller.Limits) with the real robot's tug-detection settings."""
    return dataclasses.replace(lim, tug_force=tug_force, **TUG)
