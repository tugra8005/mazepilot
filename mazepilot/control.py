"""Drone body: gz-transport link, LiDAR-to-openings perception, cell-to-cell flight.

Nothing here decides where to go. A decision maker picks a compass direction;
`fly_to_neighbour` executes it, or refuses it when the LiDAR sees a wall there.
Run with GZ_IP=127.0.0.1 (see scripts/sim.sh).
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass

from gz.msgs.boolean_pb2 import Boolean
from gz.msgs.laserscan_pb2 import LaserScan
from gz.msgs.odometry_pb2 import Odometry
from gz.msgs.twist_pb2 import Twist
from gz.transport import Node

from .maze import DIRS, Cell

# world heading of each compass direction (x = east, y = north)
HEADING = {"east": 0.0, "north": math.pi / 2, "west": math.pi, "south": -math.pi / 2}


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


@dataclass
class State:
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    yaw: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    vz: float = 0.0
    stamp: float = 0.0


class DroneLink:
    def __init__(self, ns: str = "X3", cell_size: float = 2.0, altitude: float = 1.2):
        self.cell_size = cell_size
        self.altitude = altitude
        self.node = Node()
        self.state = State()
        self.scan: LaserScan | None = None
        self.scan_stamp = 0.0
        self._lock = threading.Lock()
        self.twist_pub = self.node.advertise(f"/{ns}/gazebo/command/twist", Twist)
        self.enable_pub = self.node.advertise(f"/{ns}/enable", Boolean)
        if not self.node.subscribe(Odometry, f"/model/{ns}/odometry", self._on_odom):
            raise RuntimeError("cannot subscribe to odometry")
        if not self.node.subscribe(LaserScan, "/drone/scan", self._on_scan):
            raise RuntimeError("cannot subscribe to /drone/scan")

    # ------------------------------------------------------------ callbacks
    def _on_odom(self, msg: Odometry) -> None:
        p, q, v = msg.pose.position, msg.pose.orientation, msg.twist.linear
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        # odometry twist is in the body frame; rotate to world
        c, s = math.cos(yaw), math.sin(yaw)
        with self._lock:
            self.state = State(p.x, p.y, p.z, yaw, c * v.x - s * v.y, s * v.x + c * v.y, v.z, time.monotonic())

    def _on_scan(self, msg: LaserScan) -> None:
        with self._lock:
            self.scan = msg
            self.scan_stamp = time.monotonic()

    def wait_ready(self, timeout: float = 15.0) -> None:
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            if self.state.stamp and self.scan is not None:
                return
            time.sleep(0.1)
        raise TimeoutError("no odometry/scan: is Gazebo running with GZ_IP=127.0.0.1?")

    # ------------------------------------------------------------ actuation
    def send_world_velocity(self, vx: float, vy: float, vz: float, yaw_rate: float) -> None:
        """World-frame velocity, rotated into the vehicle's yaw frame for the controller."""
        yaw = self.state.yaw
        c, s = math.cos(yaw), math.sin(yaw)
        msg = Twist()
        msg.linear.x = c * vx + s * vy
        msg.linear.y = -s * vx + c * vy
        msg.linear.z = vz
        msg.angular.z = yaw_rate
        self.twist_pub.publish(msg)

    def hold(self) -> None:
        self.send_world_velocity(0, 0, 0, 0)

    def enable(self) -> None:
        msg = Boolean()
        msg.data = True
        for _ in range(5):
            self.enable_pub.publish(msg)
            time.sleep(0.05)

    def goto(self, x: float, y: float, z: float, tol: float = 0.12, vmax: float = 0.8,
             timeout: float = 25.0, guard: bool = True) -> bool:
        """P-controller to a world point, yaw held at 0. Returns False on timeout or guard stop."""
        t0 = time.monotonic()
        kp, kz, kyaw = 0.9, 1.2, 1.5
        while time.monotonic() - t0 < timeout:
            st = self.state
            ex, ey, ez = x - st.x, y - st.y, z - st.z
            dist = math.hypot(ex, ey)
            speed = math.hypot(st.vx, st.vy)
            if dist < tol and abs(ez) < 0.15 and speed < 0.15:
                self.hold()
                return True
            vx, vy = kp * ex, kp * ey
            n = math.hypot(vx, vy)
            if n > vmax:
                vx, vy = vx / n * vmax, vy / n * vmax
            if guard and n > 0.05:
                travel = math.atan2(vy, vx)
                ahead = self.range_toward(travel, half_width_deg=12)
                if ahead < 0.35:  # about to touch something: stop and report
                    self.hold()
                    return False
            vz = max(-0.6, min(0.6, kz * ez))
            self.send_world_velocity(vx, vy, vz, -kyaw * _wrap(st.yaw))
            time.sleep(0.05)
        self.hold()
        return False

    def takeoff(self) -> bool:
        self.enable()
        st = self.state
        return self.goto(st.x, st.y, self.altitude, tol=0.3, guard=False, timeout=20)

    def land(self) -> None:
        st = self.state
        self.goto(st.x, st.y, 0.15, tol=0.3, guard=False, timeout=15)
        self.hold()

    # ------------------------------------------------------------ perception
    def range_toward(self, world_angle: float, half_width_deg: float = 8.0) -> float:
        scan = self.scan
        if scan is None:
            return 0.0
        rel = _wrap(world_angle - self.state.yaw)
        idx = round((rel - scan.angle_min) / scan.angle_step)
        half = max(1, round(math.radians(half_width_deg) / scan.angle_step))
        n = len(scan.ranges)
        vals = [scan.ranges[(idx + k) % n] for k in range(-half, half + 1)]
        vals = [v if math.isfinite(v) else scan.range_max for v in vals]
        return min(vals)

    def sense_open(self) -> dict[str, float]:
        """Free distance toward each compass direction, in metres."""
        return {d: self.range_toward(HEADING[d]) for d in DIRS}

    def open_dirs(self, threshold: float | None = None) -> list[str]:
        # walls of the current cell are cell_size/2 from its centre; an open side sees >= 1.5 cells
        threshold = threshold if threshold is not None else 0.75 * self.cell_size
        free = self.sense_open()
        return [d for d in DIRS if free[d] > threshold]

    def current_cell(self) -> Cell:
        st = self.state
        return (math.floor(st.x / self.cell_size), math.floor(st.y / self.cell_size))

    def cell_centre(self, cell: Cell) -> tuple[float, float]:
        return ((cell[0] + 0.5) * self.cell_size, (cell[1] + 0.5) * self.cell_size)

    def fly_to_neighbour(self, direction: str) -> tuple[bool, str]:
        """Safety layer + execution. Returns (moved, reason)."""
        if direction not in DIRS:
            return False, f"unknown action {direction!r}"
        if direction not in self.open_dirs():
            return False, f"refused: LiDAR sees a wall to the {direction}"
        cell = self.current_cell()
        dx, dy = DIRS[direction]
        tx, ty = self.cell_centre((cell[0] + dx, cell[1] + dy))
        ok = self.goto(tx, ty, self.altitude)
        if not ok:
            # back to the centre of wherever we are, so the next decision starts clean
            self.goto(*self.cell_centre(self.current_cell()), self.altitude, guard=False, timeout=10)
            return False, "move aborted (obstacle or timeout)"
        return True, "ok"
