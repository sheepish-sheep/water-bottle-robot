"""
The bottle the robot picks up, in one YAML file (config/bottle.yaml): its size, the colored
band and taped markers on it, and which camera tracks what. bottle_localizer
(`-p bottle_file:=...`) and pickup_ros (`--bottle ...`) read it, so the detector specs,
feature heights and grasp height come from one place instead of half a dozen parameters.

    ros2 run water_bottle_robot bottle_profile bottle.yaml                     # check it, show the settings
    ros2 run water_bottle_robot bottle_profile bottle.yaml --sheet markers.pdf # print at 100% scale

Pure Python (yaml); no ROS.
"""
import argparse
import math
import os
import sys
from dataclasses import dataclass, field
from typing import Optional

FEATURES = ("band", "markers", "yolo")


@dataclass
class Band:
    hue: tuple = (35, 85)
    min_saturation: int = 100
    min_value: int = 60          # brightness (0-255): lower it for a dark band (a deep green reads ~40)
    bottom: float = 0.134
    top: float = 0.194

    @property
    def center(self):
        return (self.bottom + self.top) / 2


@dataclass
class Markers:
    dictionary: str = "4x4"
    ids: tuple = (10, 11, 12, 13, 14, 15)
    size: float = 0.018
    margin: float = 0.003
    center: float = 0.110
    paper_thickness: float = 0.0004


@dataclass
class BottleProfile:
    name: str = "bottle"
    diameter: float = 0.047
    height: float = 0.27
    body_height: Optional[float] = None
    grasp_height: Optional[float] = None
    band: Optional[Band] = field(default_factory=Band)
    markers: Optional[Markers] = field(default_factory=Markers)
    head: str = "band"
    gripper: str = "markers"
    yolo: str = "yolo11n.pt@320"

    @property
    def radius(self):
        return self.diameter / 2

    @property
    def grasp(self):
        return self.grasp_height if self.grasp_height is not None else 0.40 * self.height

    def detector(self, cam):
        """Detector spec (perception/detection.py) for camera 'head', 'gripper' or 'head_markers'
        (the head's image, read for the markers)."""
        f = "markers" if cam == "head_markers" else getattr(self, cam)
        if f == "band":
            b = self.band
            val = "" if int(b.min_value) == 60 else f",{int(b.min_value)}"
            return f"color:{int(b.hue[0])}-{int(b.hue[1])}@{int(b.min_saturation)}{val}"
        if f == "markers":
            m = self.markers
            d = int(m.dictionary.lower().split("x")[0])
            ids = ",".join(str(int(i)) for i in m.ids)
            return f"aruco:{ids}@{m.size}/curved={self.radius + m.paper_thickness:.4f},dict={d}"
        return "yolo:" + self.yolo

    def feature_height(self, cam):
        """Height of what that camera detects above the bottle's bottom (m); -1 = the whole bottle."""
        f = "markers" if cam == "head_markers" else getattr(self, cam)
        return {"band": self.band.center if self.band else -1.0,
                "markers": self.markers.center if self.markers else -1.0}.get(f, -1.0)

    def localizer_params(self):
        p = {"diameter": self.diameter, "bottle_height": self.height}
        for cam in ("head", "gripper"):
            p[f"{cam}.detector"] = self.detector(cam)
            p[f"{cam}.feature_height"] = float(self.feature_height(cam))
        if self.markers is not None and self.head != "markers":
            # the head also reads the markers: up close (~1.2 m) they confirm a band sighting
            p["head_markers.detector"] = self.detector("head_markers")
            p["head_markers.feature_height"] = float(self.feature_height("head_markers"))
        return p

    def problems(self):
        """Things that will make it fail, as sentences (empty: looks fine)."""
        out = []
        for cam in ("head", "gripper"):
            f = getattr(self, cam)
            if f not in FEATURES:
                out.append(f"{cam}: '{f}' isn't one of {FEATURES}")
            elif f != "yolo" and getattr(self, f) is None:
                out.append(f"{cam} tracks the {f}, but the file has no '{f}' section")
        g, fingers = self.grasp, 0.025          # the finger pads cover ~2.5 cm either side of the grasp
        if not 0.2 * self.height <= g <= 0.7 * self.height:
            out.append(f"grasp_height {g:.3f} m: keep it between 20% and 70% of the height")
        if self.band:
            b = self.band
            if b.bottom < g + fingers:
                out.append(f"the band starts {b.bottom:.3f} m up, under the fingers (they reach "
                           f"{g + fingers:.3f}): the head can't check the grasp. Move it up.")
            if b.top > (self.body_height or self.height):
                out.append(f"the band goes up to {b.top:.3f} m, above the straight part of the bottle")
        if self.markers:
            m = self.markers
            circ = math.pi * (self.diameter + 2 * m.paper_thickness)
            need = len(m.ids) * (m.size + 2 * m.margin)
            if need > circ + 1e-4:
                fit = int(circ // (m.size + 2 * m.margin))
                out.append(f"{len(m.ids)} markers need {need * 100:.1f} cm of the {circ * 100:.1f} cm circumference: "
                           f"use {fit}, or smaller ones")
            wrap = math.degrees(m.size / self.radius)
            if wrap > 50:
                out.append(f"each marker wraps {wrap:.0f} deg of the bottle: too curved to decode reliably "
                           f"(keep it under ~50 deg: size <= {math.radians(50) * self.radius * 100:.1f} cm)")
            if len(m.ids) * (m.size + 2 * m.margin) < 0.8 * circ:
                out.append("the markers cover under 80% of the way around: from some sides none faces the camera")
            lo, hi = m.center - m.size / 2, m.center + m.size / 2
            if hi > (self.body_height or self.height):
                out.append("the marker ring is above the straight part of the bottle")
            if self.band and not (hi <= self.band.bottom or lo >= self.band.top):
                out.append("the band covers the markers")
        return out

    def summary(self):
        lines = [f"{self.name}: {self.diameter * 100:.1f} cm wide, {self.height * 100:.1f} cm tall, "
                 f"grasped {self.grasp * 100:.1f} cm up"]
        if self.band:
            lines.append(f"  band     {self.band.bottom * 100:.1f}-{self.band.top * 100:.1f} cm, hue "
                         f"{self.band.hue[0]}-{self.band.hue[1]}")
        if self.markers:
            m = self.markers
            lines.append(f"  markers  {len(m.ids)} x {m.size * 100:.1f} cm ({m.dictionary}, ids {list(m.ids)}), "
                         f"ring centered {m.center * 100:.1f} cm up")
        for k, v in self.localizer_params().items():
            lines.append(f"  {k:24s} {v}")
        return "\n".join(lines)


def resolve(path):
    """A path, or a bare name in the package's config folder (installed share/, or the source tree)."""
    if os.path.isfile(path):
        return path
    cands = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config", path)]
    try:
        from ament_index_python.packages import get_package_share_directory
        cands.insert(0, os.path.join(get_package_share_directory("water_bottle_robot"), "config", path))
    except Exception:
        pass
    for c in cands:
        if os.path.isfile(c):
            return c
    raise FileNotFoundError(f"no bottle file '{path}' (looked in {[path] + cands})")


def from_dict(d):
    d = dict(d or {})
    known = {"name", "diameter", "height", "body_height", "grasp_height", "band", "markers", "head", "gripper", "yolo"}
    extra = set(d) - known
    if extra:
        raise ValueError(f"unknown keys in the bottle file: {sorted(extra)}")
    band = d.pop("band", {})
    mk = d.pop("markers", {})
    p = BottleProfile(**d)
    p.band = None if band is None else Band(**{**band, **({"hue": tuple(band["hue"])} if "hue" in band else {})})
    p.markers = None if mk is None else Markers(**{**mk, **({"ids": tuple(mk["ids"])} if "ids" in mk else {})})
    return p


def load(path) -> BottleProfile:
    import yaml
    with open(resolve(path)) as f:
        return from_dict(yaml.safe_load(f))


def marker_sheet(p: BottleProfile, out):
    """A printable page (PDF or PNG at 600 dpi), true to scale: the markers as one strip to wrap
    around the bottle, the same markers cut-out style, a band template, and a 5 cm check bar."""
    import cv2
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    m = p.markers
    if m is None:
        raise ValueError("the bottle file has no markers section")
    n = int(m.dictionary.lower().split("x")[0])
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, f"DICT_{n}X{n}_50" if n == 4 else f"DICT_{n}X{n}_250"))
    gen = getattr(cv2.aruco, "generateImageMarker", None) or cv2.aruco.drawMarker
    W, H = 8.5 * 0.0254, 11 * 0.0254           # letter; A4 also fits (all within 18 cm x 24 cm)
    fig = plt.figure(figsize=(8.5, 11))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")
    cell = m.size + 2 * m.margin
    x0, y = 0.02, 0.025
    ax.text(x0, y, f"{p.name}: print at 100% (no 'fit to page'). The bar must measure 5.0 cm.", fontsize=10)
    y += 0.008
    ax.plot([x0, x0 + 0.05], [y + 0.004] * 2, "k", lw=3)
    ax.text(x0 + 0.055, y + 0.006, "5 cm", fontsize=8)
    y += 0.02
    ax.text(x0, y, f"1) Strip: {len(m.ids)} x {m.size * 100:.1f} cm markers (DICT_{n}X{n}), cut on the dashed "
            f"line, wrap around the bottle with its center {m.center * 100:.1f} cm above the bottom.", fontsize=8)
    y += 0.008
    for k, mid in enumerate(m.ids):
        img = gen(d, int(mid), 400)
        xa = x0 + k * cell + m.margin
        ax.imshow(img, cmap="gray", vmin=0, vmax=255, extent=(xa, xa + m.size, y + m.margin + m.size, y + m.margin),
                  interpolation="nearest")
        ax.text(xa + m.size / 2, y + cell + 0.004, str(mid), fontsize=6, ha="center")
    ax.add_patch(plt.Rectangle((x0, y), cell * len(m.ids), cell, fill=False, ls="--", lw=0.5))
    circ = math.pi * (p.diameter + 2 * m.paper_thickness)
    ax.text(x0, y + cell + 0.012, f"strip {cell * len(m.ids) * 100:.1f} cm; the bottle's circumference is "
            f"{circ * 100:.1f} cm: the ends should almost meet. Edges vertical; tape only the white margin.",
            fontsize=7)
    y += cell + 0.03
    ax.text(x0, y, "2) Spares, cut one by one on the dashed lines:", fontsize=8)
    y += 0.008
    for k, mid in enumerate(m.ids):
        xa = x0 + k * (cell + 0.006)
        ax.imshow(gen(d, int(mid), 400), cmap="gray", vmin=0, vmax=255,
                  extent=(xa + m.margin, xa + m.margin + m.size, y + m.margin + m.size, y + m.margin),
                  interpolation="nearest")
        ax.add_patch(plt.Rectangle((xa, y), cell, cell, fill=False, ls="--", lw=0.5))
    y += cell + 0.02
    if p.band:
        b = p.band
        hue = (b.hue[0] + b.hue[1]) / 2 * 2 / 360          # OpenCV hue (0-180) -> matplotlib (0-1)
        import colorsys
        col = colorsys.hsv_to_rgb(hue, 1.0, 0.75)
        ax.text(x0, y, f"3) Band: {(b.top - b.bottom) * 100:.1f} cm tall, {b.bottom * 100:.1f}-{b.top * 100:.1f} cm "
                "above the bottom, all the way around.", fontsize=8)
        ax.text(x0, y + 0.006, "Matte colored tape or paper works better than a glossy print; this shows its length.",
                fontsize=7)
        y += 0.012
        ax.add_patch(plt.Rectangle((x0, y), min(circ, W - 2 * x0), b.top - b.bottom, color=col))
        y += b.top - b.bottom + 0.015
    ax.text(x0, y, f"Heights above the bottom: fingers close at {p.grasp * 100:.1f} cm, marker ring centered at "
            f"{m.center * 100:.1f} cm" + (f", band {p.band.bottom * 100:.1f}-{p.band.top * 100:.1f} cm." if p.band
                                          else "."), fontsize=8)
    fig.savefig(out, dpi=600)
    plt.close(fig)
    return out


def side_view(p: BottleProfile, out):
    """A to-scale side view of the bottle: band, marker ring, where the fingers close."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4.2, 6))
    r = p.radius * 100
    ax.add_patch(plt.Rectangle((-r, 0), 2 * r, p.height * 100, fill=False, lw=1.5))
    if p.band:
        ax.add_patch(plt.Rectangle((-r, p.band.bottom * 100), 2 * r, (p.band.top - p.band.bottom) * 100,
                                   color="#2bb32b"))
        ax.text(r + 1.2, p.band.center * 100, f"color band {p.band.bottom * 100:.1f}-{p.band.top * 100:.1f} cm\n"
                "(head camera: finds it, checks the grasp)", va="center", fontsize=8)
    if p.markers:
        m = p.markers
        ax.add_patch(plt.Rectangle((-r, (m.center - m.size / 2) * 100), 2 * r, m.size * 100, color="k"))
        ax.text(r + 1.2, m.center * 100, f"{len(m.ids)} x {m.size * 100:.1f} cm ArUco ring\n(gripper camera: "
                "close-up position)", va="center", fontsize=8)
    g = p.grasp * 100
    ax.add_patch(plt.Rectangle((-r - 0.8, g - 2.5), 0.8, 5, color="#c33", alpha=0.6))
    ax.add_patch(plt.Rectangle((r, g - 2.5), 0.8, 5, color="#c33", alpha=0.6))
    ax.text(r + 1.2, g, f"fingers close at {g:.1f} cm", va="center", fontsize=8, color="#c33")
    ax.set_xlim(-r - 2, r + 16)
    ax.set_ylim(-1, p.height * 100 + 2)
    ax.set_aspect("equal")
    ax.set_ylabel("cm above the bottom")
    ax.set_xticks([])
    for k in ("top", "right", "bottom"):
        ax.spines[k].set_visible(False)
    ax.set_title(f"{p.name}: {p.diameter * 100:.1f} cm x {p.height * 100:.1f} cm", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file", nargs="?", default="bottle.yaml")
    ap.add_argument("--sheet", help="write the printable markers + band page here (.pdf or .png)")
    ap.add_argument("--side-view", help="write a to-scale side view of the bottle here (.png)")
    args = ap.parse_args(argv)
    p = load(args.file)
    print(p.summary())
    probs = p.problems()
    for s in probs:
        print("PROBLEM:", s)
    if args.sheet:
        print("wrote", marker_sheet(p, args.sheet))
    if args.side_view:
        print("wrote", side_view(p, args.side_view))
    return 1 if probs else 0


if __name__ == "__main__":
    sys.exit(main())
