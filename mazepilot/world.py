"""Write a Gazebo world: generated maze + X3 drone with velocity control and LiDAR.

Topics (gz-transport):
  /X3/gazebo/command/twist   gz.msgs.Twist    velocity command (controller frame, see control.py)
  /X3/enable                 gz.msgs.Boolean  arm the velocity controller
  /model/X3/odometry         gz.msgs.Odometry pose and velocity
  /drone/scan                gz.msgs.LaserScan 360 samples, index 0 = -pi (behind)
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

from .maze import Maze, generate, to_sdf_model

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"

_ROTORS = [(0, "ccw", 1), (1, "ccw", 1), (2, "cw", -1), (3, "cw", -1)]


def _drone(x: float, y: float) -> str:
    motors = "\n".join(
        f"""      <plugin filename="gz-sim-multicopter-motor-model-system" name="gz::sim::systems::MulticopterMotorModel">
        <robotNamespace>X3</robotNamespace>
        <jointName>X3/rotor_{i}_joint</jointName>
        <linkName>X3/rotor_{i}</linkName>
        <turningDirection>{turn}</turningDirection>
        <timeConstantUp>0.0125</timeConstantUp>
        <timeConstantDown>0.025</timeConstantDown>
        <maxRotVelocity>800.0</maxRotVelocity>
        <motorConstant>8.54858e-06</motorConstant>
        <momentConstant>0.016</momentConstant>
        <commandSubTopic>gazebo/command/motor_speed</commandSubTopic>
        <actuator_number>{i}</actuator_number>
        <rotorDragCoefficient>8.06428e-05</rotorDragCoefficient>
        <rollingMomentCoefficient>1e-06</rollingMomentCoefficient>
        <motorSpeedPubTopic>motor_speed/{i}</motorSpeedPubTopic>
        <rotorVelocitySlowdownSim>10</rotorVelocitySlowdownSim>
        <motorType>velocity</motorType>
      </plugin>"""
        for i, turn, _ in _ROTORS
    )
    rotors = "\n".join(
        f"""          <rotor>
            <jointName>X3/rotor_{i}_joint</jointName>
            <forceConstant>8.54858e-06</forceConstant>
            <momentConstant>0.016</momentConstant>
            <direction>{direction}</direction>
          </rotor>"""
        for i, _, direction in _ROTORS
    )
    return f"""    <include>
      <uri>model://x3</uri>
      <name>X3</name>
      <pose>{x:.3f} {y:.3f} 0.05 0 0 0</pose>
{motors}
      <plugin filename="gz-sim-multicopter-control-system" name="gz::sim::systems::MulticopterVelocityControl">
        <robotNamespace>X3</robotNamespace>
        <commandSubTopic>gazebo/command/twist</commandSubTopic>
        <enableSubTopic>enable</enableSubTopic>
        <comLinkName>X3/base_link</comLinkName>
        <velocityGain>2.7 2.7 2.7</velocityGain>
        <attitudeGain>2 3 0.15</attitudeGain>
        <angularRateGain>0.4 0.52 0.18</angularRateGain>
        <maximumLinearAcceleration>2 2 2</maximumLinearAcceleration>
        <rotorConfiguration>
{rotors}
        </rotorConfiguration>
      </plugin>
      <plugin filename="gz-sim-odometry-publisher-system" name="gz::sim::systems::OdometryPublisher">
        <dimensions>3</dimensions>
      </plugin>
    </include>"""


def world_sdf(maze: Maze, cell_size: float = 2.0) -> str:
    sx, sy = (maze.start[0] + 0.5) * cell_size, (maze.start[1] + 0.5) * cell_size
    span_x, span_y = maze.width * cell_size, maze.height * cell_size
    # camera nearly straight above the maze centre, tilted to look north
    h = max(span_x, span_y) * 1.3
    pitch = 1.3
    cam = f"{span_x * 0.5:.2f} {span_y * 0.5 - h / math.tan(pitch):.2f} {h:.2f} 0 {pitch} 1.5708"
    return f"""<?xml version="1.0"?>
<sdf version="1.9">
  <world name="maze_world">
    <physics name="1ms" type="ignored">
      <max_step_size>0.001</max_step_size>
      <real_time_factor>1.0</real_time_factor>
    </physics>
    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
    <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
    <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors">
      <render_engine>ogre2</render_engine>
    </plugin>

    <gui fullscreen="0">
      <plugin filename="MinimalScene" name="3D View">
        <gz-gui><title>3D View</title><property type="bool" key="showTitleBar">false</property><property type="string" key="state">docked</property></gz-gui>
        <engine>ogre2</engine>
        <scene>scene</scene>
        <ambient_light>0.5 0.5 0.5</ambient_light>
        <background_color>0.75 0.82 0.9</background_color>
        <camera_pose>{cam}</camera_pose>
      </plugin>
      <plugin filename="GzSceneManager" name="Scene Manager"><gz-gui><property key="state" type="string">floating</property><property key="width" type="double">5</property><property key="height" type="double">5</property><property key="showTitleBar" type="bool">false</property></gz-gui></plugin>
      <plugin filename="InteractiveViewControl" name="Interactive view control"><gz-gui><property key="state" type="string">floating</property><property key="width" type="double">5</property><property key="height" type="double">5</property><property key="showTitleBar" type="bool">false</property></gz-gui></plugin>
      <plugin filename="CameraTracking" name="Camera Tracking"><gz-gui><property key="state" type="string">floating</property><property key="width" type="double">5</property><property key="height" type="double">5</property><property key="showTitleBar" type="bool">false</property></gz-gui></plugin>
      <plugin filename="WorldControl" name="World control">
        <gz-gui><title>World control</title><property type="bool" key="showTitleBar">false</property><property type="bool" key="resizable">false</property><property type="double" key="height">72</property><property type="double" key="z">1</property><property type="string" key="state">floating</property>
          <anchors target="3D View"><line own="left" target="left"/><line own="bottom" target="bottom"/></anchors>
        </gz-gui>
        <play_pause>true</play_pause><step>true</step><start_paused>false</start_paused>
      </plugin>
      <plugin filename="VisualizeLidar" name="Visualize Lidar"><gz-gui><property key="state" type="string">docked_collapsed</property></gz-gui></plugin>
    </gui>

    <light type="directional" name="sun">
      <cast_shadows>true</cast_shadows>
      <pose>0 0 10 0 0 0</pose>
      <diffuse>0.8 0.8 0.8 1</diffuse>
      <specular>0.2 0.2 0.2 1</specular>
      <direction>-0.5 0.1 -0.9</direction>
    </light>

    <model name="ground_plane">
      <static>true</static>
      <link name="link">
        <collision name="c"><geometry><plane><normal>0 0 1</normal><size>{span_x + 20} {span_y + 20}</size></plane></geometry></collision>
        <visual name="v"><geometry><plane><normal>0 0 1</normal><size>{span_x + 20} {span_y + 20}</size></plane></geometry>
          <material><ambient>0.35 0.4 0.32 1</ambient><diffuse>0.45 0.5 0.4 1</diffuse></material>
        </visual>
      </link>
    </model>

{to_sdf_model(maze, cell_size)}

{_drone(sx, sy)}
  </world>
</sdf>
"""


def write_world(maze: Maze, path: Path, cell_size: float = 2.0, meta: dict | None = None) -> Path:
    """Write the .sdf and a .json next to it (the runner reads cell size, start and goal from it)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(world_sdf(maze, cell_size))
    info = {
        "width": maze.width,
        "height": maze.height,
        "start": list(maze.start),
        "goal": list(maze.goal),
        "cell_size": cell_size,
        "openings": {f"{x},{y}": sorted(d) for (x, y), d in maze.openings.items()},
        **(meta or {}),
    }
    path.with_suffix(".json").write_text(json.dumps(info, indent=1))
    return path


def load_maze(json_path: Path) -> tuple[Maze, float]:
    info = json.loads(json_path.read_text())
    maze = Maze(info["width"], info["height"], tuple(info["start"]), tuple(info["goal"]))
    for key, dirs in info["openings"].items():
        x, y = map(int, key.split(","))
        maze.openings[(x, y)] = set(dirs)
    return maze, float(info["cell_size"])


def random_params(seed: int) -> dict:
    """Size and loop density derived from the seed, so the seed alone reproduces the maze."""
    rng = random.Random(seed)
    return {"width": rng.randint(5, 9), "height": rng.randint(5, 9), "loops": round(rng.uniform(0.0, 0.3), 2)}


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate a maze world for Gazebo")
    ap.add_argument("--random", action="store_true",
                    help="new random maze: random seed (unless --seed), size 5-9 x 5-9, loop density 0-0.3")
    ap.add_argument("--width", type=int, default=6)
    ap.add_argument("--height", type=int, default=6)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--loops", type=float, default=0.15)
    ap.add_argument("--start", default="0,0", help="start cell x,y")
    ap.add_argument("--goal", default=None, help="goal cell x,y (default: far corner)")
    ap.add_argument("--out", type=Path, default=ROOT / "worlds" / "generated" / "maze.sdf")
    a = ap.parse_args()
    if a.random:
        # 100000-999999: outside the train (0-2999), validation (50000-) and test (90000-) seeds
        seed = a.seed if a.seed is not None else random.SystemRandom().randint(100_000, 999_999)
        p = random_params(seed)
        width, height, loops = p["width"], p["height"], p["loops"]
    else:
        seed = a.seed if a.seed is not None else 0
        width, height, loops = a.width, a.height, a.loops
    cell = lambda t: tuple(int(v) for v in t.split(","))
    maze = generate(width, height, seed, loops, cell(a.start), cell(a.goal) if a.goal else None)
    write_world(maze, a.out, meta={"seed": seed, "loops": loops})
    print(maze.ascii())
    print(f"maze {width}x{height}, seed {seed}, loops {loops}, start {maze.start}, goal {maze.goal}")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
