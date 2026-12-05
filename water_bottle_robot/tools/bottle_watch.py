"""
Watch the bottle localizer live, one line per second (nothing moves):

    ros2 run water_bottle_robot bottle_watch            # --rate 2 for twice a second

    x +1.203 y -0.301 z +0.850 m (odom) | from robot: 0.92 m ahead 0.31 m right, 0.85 m up
        | +-1.2 cm | head 0.1s gripper 2.5s | head 15fps gripper 10fps

"from robot" is in base_link (x ahead, y left), from TF. "+-" is the largest 1-sigma axis.
The age after each camera is how long ago it last saw the bottle.
"""
import argparse
import json
import sys


def fmt(s, base=None):
    cams = " ".join(f"{k} {v.get('fps', 0):.0f}fps {v.get('cands', 0)} cand"
                    + (f" (skipped {v['skips']})" if v.get("skips") else "")
                    for k, v in (s.get("cameras") or {}).items())
    if not s.get("seen"):
        return f"not seen | {cams} | frame {s.get('frame')}"
    x, y, z = s["position"]
    sd = max(s["cov"][i][i] for i in range(3)) ** 0.5 * 100
    src = " ".join(f"{k} {v:.1f}s" for k, v in (s.get("sources") or {}).items())
    out = f"x {x:+.3f} y {y:+.3f} z {z:+.3f} m ({s.get('frame')})"
    if base is not None:
        bx, by, bz = base
        side = f"{abs(by):.2f} m {'left' if by >= 0 else 'right'}"
        out += f" | from robot: {bx:.2f} m {'ahead' if bx >= 0 else 'behind'} {side}, {bz:.2f} m up"
    return f"{out} | +-{sd:.1f} cm | {src} | {cams}"


def main(argv=None):
    import rclpy
    import rclpy.duration
    import tf2_ros
    from geometry_msgs.msg import PointStamped
    from rclpy.utilities import remove_ros_args
    from std_msgs.msg import String
    argv = remove_ros_args(sys.argv if argv is None else ["bottle_watch"] + list(argv))[1:]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rate", type=float, default=1.0, help="lines per second")
    args = ap.parse_args(argv)

    rclpy.init()
    node = rclpy.create_node("bottle_watch")
    buf = tf2_ros.Buffer()
    tf2_ros.TransformListener(buf, node)
    latest = {}
    node.create_subscription(String, "/bottle/state", lambda m: latest.__setitem__("s", m.data), 10)

    def show():
        if "s" not in latest:
            print("waiting for /bottle/state (is bottle_localizer running?)", flush=True)
            return
        s = json.loads(latest["s"])
        base = None
        if s.get("seen"):
            try:
                import tf2_geometry_msgs  # noqa: F401  (registers PointStamped with tf2)
                p = PointStamped()
                p.header.frame_id = s["frame"]
                p.point.x, p.point.y, p.point.z = s["position"]
                q = buf.transform(p, "base_link", timeout=rclpy.duration.Duration(seconds=0.05))
                base = (q.point.x, q.point.y, q.point.z)
            except Exception:
                base = None
        print(fmt(s, base), flush=True)

    node.create_timer(1.0 / max(0.1, args.rate), show)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
