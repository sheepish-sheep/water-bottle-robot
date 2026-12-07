"""go_to_fountain's pure helpers: the reachability check for a recorded fountain spot, and the path geometry."""
import math

import numpy as np
import yaml

from water_bottle_robot.navigation.go_to_fountain import (BLOCKED_COST, check_spot, closest_index, heading_to,
                                                          lookahead_point, map_on_grid, path_length, ProgressWatch,
                                                          scanned_floor)

RES, OX, OY = 0.05, -1.0, -2.0   # 1 m x 1 m costmap (20 x 20 cells), origin not at 0 to catch index mixups


def grid(fill=0):
    return np.full((20, 20), fill, dtype=np.int16)


def cell_center(r, c):
    return OX + (c + 0.5) * RES, OY + (r + 0.5) * RES


def run(cost, x, y, map_vals=None, floor=None, search_r=1.5):
    return check_spot(cost.ravel().tolist(), cost.shape[1], cost.shape[0], RES, OX, OY, x, y,
                      map_vals=map_vals, floor=floor, search_r=search_r)


def test_free_spot_is_ok():
    assert run(grid(10), *cell_center(5, 7)) == (10, True, None)


def test_row_is_y_and_column_is_x():
    g = grid(0)
    g[3, 15] = 100                       # row 3 = y, column 15 = x
    assert run(g, *cell_center(3, 15))[:2] == (100, False)
    assert run(g, *cell_center(15, 3))[:2] == (0, True)


def test_keepout_spot_offers_nearest_reachable_cell():
    cost = grid(0)
    cost[:, :10] = 100                   # keep-out over the left half (x < -0.5); the map there is open floor
    x, y = cell_center(10, 8)            # 2 cells inside it
    here, fine, (nx, ny) = run(cost, x, y, map_vals=grid(0))
    assert here == 100 and not fine
    assert math.isclose(ny, y) and math.isclose(nx, cell_center(10, 10)[0])  # first free column, same row


def test_never_offers_a_spot_on_the_other_side_of_a_wall():
    # robot in a keep-out strip against a wall (column 10); open floor right behind the wall, the
    # hallway 7 cells the other way; both sides join far away (rows 17-19), like real hallways
    cost, m = grid(100), grid(0)
    m[:17, 10] = 100                     # the wall, with a way around it at the bottom
    cost[:, 11:] = 0                     # just behind the wall: plannable, but not reachable nearby
    cost[:, :3] = 0                      # the hallway, on the robot's side
    cost[17:, :] = 0                     # where the two sides meet
    here, fine, (nx, ny) = run(cost, *cell_center(5, 9), map_vals=m, search_r=0.4)
    assert not fine
    assert nx < cell_center(0, 3)[0]     # in the hallway, not behind the wall
    # without the map it can't tell, and takes the closer one
    assert run(cost, *cell_center(5, 9), search_r=0.4)[2][0] > cell_center(0, 10)[0]


def test_never_slips_through_a_sloped_wall():
    # a diagonal wall (cells touching only at corners), keep-out on the robot's side, free floor
    # right behind the wall, and the hallway farther away on the robot's side; the two sides join
    # at the bottom-right corner
    cost, m = grid(100), grid(0)
    for i in range(19):
        m[i, i] = 100                    # wall along the diagonal; robot's side is below it (r > c)
    for r in range(20):
        for c in range(20):
            if c > r:
                cost[r, c] = 0           # behind the wall: plannable, but not reachable nearby
    cost[17:, :3] = 0                    # the hallway on the robot's side, in the far corner
    cost[19, :] = 0                      # the way around the end of the wall
    here, fine, (nx, ny) = run(cost, *cell_center(10, 8), map_vals=m)
    assert not fine
    r, c = int((ny - OY) / RES), int((nx - OX) / RES)
    assert r > c                         # on the robot's side, not just behind the wall


def test_never_offers_grey_space_cut_off_from_the_hallways():
    # WVH case: robot deep in a keep-out zone; on one side, grey (never scanned) space, which the
    # map turns into free floor and which is BIGGER than the hallways (like the space around the
    # building); on the other, the scanned hallway. Nav2 can plan into the grey only from inside it.
    cost = grid(100)                     # map is open floor everywhere (keep-out isn't on the map)
    cost[0:8, :] = 0                     # grey space (160 cells), 2 rows from the robot
    cost[13:, :] = 0                     # the hallway (140 cells), 4 rows from the robot
    floor = grid(0)
    floor[13:, :] = 1                    # only the hallway was scanned
    here, fine, (nx, ny) = run(cost, *cell_center(9, 10), map_vals=grid(0), floor=floor)
    assert here == 100 and not fine
    assert np.allclose((nx, ny), cell_center(13, 10))
    # standing in the grey: plannable there, but not from the hallway
    here, fine, near = run(cost, *cell_center(3, 10), map_vals=grid(0), floor=floor)
    assert here == 0 and not fine and np.allclose(near, cell_center(13, 10))
    # standing in the hallway is fine
    assert run(cost, *cell_center(16, 10), map_vals=grid(0), floor=floor)[:2] == (0, True)
    # without the map image it can't tell grey from scanned floor and offers the nearer one
    assert np.allclose(run(cost, *cell_center(9, 10), map_vals=grid(0))[2], cell_center(7, 10))


def test_scanned_floor_reads_the_map_image(tmp_path):
    # 3 x 2 image, top row: white, grey (205), black; bottom row: white, white, grey
    (tmp_path / "m.pgm").write_bytes(b"P5\n# made by a test\n3 2\n255\n" + bytes([254, 205, 0, 254, 254, 205]))
    (tmp_path / "m.yaml").write_text("image: m.pgm\nresolution: 0.5\norigin: [1.0, 2.0, 0]\nnegate: 0\n"
                                     "occupied_thresh: 0.65\nfree_thresh: 0.25\n")
    data, info = scanned_floor(str(tmp_path / "m.yaml"))
    assert info == (3, 2, 0.5, 1.0, 2.0)
    assert data == [1, 1, 0, 1, 0, 0]    # OccupancyGrid order: bottom row first
    (tmp_path / "p.pgm").write_text("P2\n3 2\n255\n254 205 0\n254 254 205\n")
    (tmp_path / "p.yaml").write_text("image: p.pgm\nresolution: 0.5\norigin: [1.0, 2.0, 0]\n")
    assert scanned_floor(str(tmp_path / "p.yaml"))[0] == data


def test_inscribed_cost_counts_as_blocked_and_unknown_is_never_offered():
    g = grid(-1)                         # all unknown
    g[10, 10] = BLOCKED_COST             # right next to a wall
    g[10, 14] = BLOCKED_COST - 1         # just reachable
    g[10, 11:14] = 50                    # a corridor of known cells to get there
    here, fine, near = run(g, *cell_center(10, 10))
    assert here == BLOCKED_COST and not fine
    assert np.allclose(near, cell_center(10, 11))


def test_nearest_spot_saves_as_plain_yaml():
    g = grid(0)
    g[:, :10] = 100
    _, _, near = run(g, *cell_center(10, 8))
    assert "!!python" not in yaml.safe_dump({"x": near[0], "y": near[1]})


def test_map_on_grid_resamples_and_pads_with_unknown():
    m = np.zeros((5, 5), dtype=np.int16)     # map: 0.1 m cells covering only the costmap's lower-left 0.5 m
    m[2, 3] = 100
    out = map_on_grid(20, 20, RES, OX, OY, m.ravel().tolist(), 5, 5, 0.1, OX, OY)
    assert out.shape == (20, 20)
    assert (out[4:6, 6:8] == 100).all() and out[4, 5] == 0    # one 0.1 m cell -> 2 x 2 costmap cells
    assert (out[10:, :] == -1).all() and (out[:, 10:] == -1).all()


def test_nothing_reachable_nearby():
    g = grid(100)
    g[0, 0] = 0
    assert run(g, *cell_center(19, 19), search_r=0.3) == (100, False, None)


def test_off_the_map():
    assert run(grid(0), 50.0, 50.0) == (None, False, None)


def test_path_helpers():
    pts = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [2.0, 1.0]])
    assert path_length(pts) == 3.0
    i, d = closest_index(pts, 1.9, 0.2, start=1)
    assert i == 2 and math.isclose(d, math.hypot(0.1, 0.2))
    assert np.allclose(lookahead_point(pts, 0, 0.0, 0.0, 1.5), [2.0, 0.0])
    assert np.allclose(lookahead_point(pts, 0, 0.0, 0.0, 10.0), [2.0, 1.0])   # path end if nothing is that far
    assert math.isclose(heading_to(0.0, 1.0, 0.0, 0.0, 0.0), math.pi / 2)   # left = +


def test_watch_catches_a_robot_frozen_in_place():
    # sim trial: avoidance said ~0 m/s and ~0 rad/s at 0.45 m from a box, for 265 s
    w = ProgressWatch(still_s=4.0)
    hits = [w.update(t * 0.1, 1.85, -2.40, -2.0, 2.0) for t in range(60)]
    assert hits[:40] == [None] * 40 and any(hits[41:]) and "hasn't moved" in [h for h in hits if h][0]


def test_watch_turning_in_place_is_not_stuck():
    w = ProgressWatch(still_s=4.0, progress_s=1e9)
    assert not any(w.update(t * 0.1, 0.0, 0.0, 0.5 * t * 0.1, 5.0) for t in range(200))


def test_watch_catches_wiggling_without_progress_and_then_starts_over():
    w = ProgressWatch(still_s=4.0, progress_s=30.0)
    hits = [w.update(t * 0.1, 0.1 * (t % 2), 0.0, 0.0, 5.0 + 0.05 * (t % 2)) for t in range(400)]
    first = next(i for i, h in enumerate(hits) if h)
    assert 299 <= first <= 302 and "closer" in hits[first]
    assert not any(hits[first + 1:first + 290])        # watched afresh after a hit


def test_watch_steady_progress_is_fine():
    w = ProgressWatch()
    assert not any(w.update(t * 0.1, 0.02 * t, 0.0, 0.0, 20.0 - 0.02 * t) for t in range(900))


def test_prefers_a_roomy_spot_over_one_squeezed_against_the_keepout():
    """Recording at the WVH fountain offered a spot 0.28 m from a wall: reachable, but with no room to
    turn. With prefer_cost it offers the closest spot farther out (cost <= prefer_cost) instead."""
    cost = grid(0)
    cost[:, :10] = 100                   # keep-out on the left
    for c, v in ((10, 95), (11, 90), (12, 85), (13, 70)):    # inflation falling off away from it
        cost[:, c] = v
    x, y = cell_center(10, 8)
    _, _, (nx, _) = check_spot(cost.ravel().tolist(), 20, 20, RES, OX, OY, x, y, map_vals=grid(0).ravel().tolist())
    assert math.isclose(nx, cell_center(10, 10)[0])                      # old: right at the edge
    _, _, (nx, ny) = check_spot(cost.ravel().tolist(), 20, 20, RES, OX, OY, x, y, map_vals=grid(0).ravel().tolist(),
                                prefer_cost=78)
    assert math.isclose(nx, cell_center(10, 13)[0]) and math.isclose(ny, y)   # the first roomy column
    cost[:, 13:] = 90                    # nothing roomy anywhere: falls back to the closest reachable one
    _, _, (nx, _) = check_spot(cost.ravel().tolist(), 20, 20, RES, OX, OY, x, y, map_vals=grid(0).ravel().tolist(),
                               prefer_cost=78)
    assert math.isclose(nx, cell_center(10, 10)[0])
