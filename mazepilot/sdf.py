"""Gazebo SDF text for a maze world: walls, goal marker, X3 drone with velocity control and LiDAR.

Topics (gz-transport):
  /X3/gazebo/command/twist   gz.msgs.Twist    velocity command (controller frame, see control.py)
  /X3/enable                 gz.msgs.Boolean  arm the velocity controller
  /model/X3/odometry         gz.msgs.Odometry pose and velocity
  /drone/scan                gz.msgs.LaserScan 360 samples, index 0 = -pi (behind)
"""

from __future__ import annotations

import math

from .maze import Maze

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


def _wall_segments(maze: Maze) -> list[tuple[float, float, float, float]]:
    """Wall segments as (x0, y0, x1, y1) in cell units, merged along straight runs."""
    horiz: list[tuple[int, int, int]] = []  # (y_line, x_from, x_to)
    vert: list[tuple[int, int, int]] = []   # (x_line, y_from, y_to)
    for y_line in range(maze.height + 1):
        run = None
        for x in range(maze.width + 1):
            closed = False
            if x < maze.width:
                below, above = (x, y_line - 1), (x, y_line)
                closed = not (maze.inside(below) and maze.is_open(below, "north"))
                if not maze.inside(below) and not maze.inside(above):
                    closed = False
            if closed and run is None:
                run = x
            elif not closed and run is not None:
                horiz.append((y_line, run, x))
                run = None
    for x_line in range(maze.width + 1):
        run = None
        for y in range(maze.height + 1):
            closed = False
            if y < maze.height:
                left = (x_line - 1, y)
                closed = not (maze.inside(left) and maze.is_open(left, "east"))
            if closed and run is None:
                run = y
            elif not closed and run is not None:
                vert.append((x_line, run, y))
                run = None
    segs = [(float(a), float(yl), float(b), float(yl)) for yl, a, b in horiz]
    segs += [(float(xl), float(a), float(xl), float(b)) for xl, a, b in vert]
    return segs


def to_sdf_model(maze: Maze, cell_size: float = 2.0, wall_height: float = 2.5, thickness: float = 0.12) -> str:
    links = []
    for i, (x0, y0, x1, y1) in enumerate(_wall_segments(maze)):
        cx, cy = (x0 + x1) / 2 * cell_size, (y0 + y1) / 2 * cell_size
        if y0 == y1:
            sx, sy = (x1 - x0) * cell_size + thickness, thickness
        else:
            sx, sy = thickness, (y1 - y0) * cell_size + thickness
        geom = f"<geometry><box><size>{sx:.3f} {sy:.3f} {wall_height}</size></box></geometry>"
        links.append(
            f"""      <link name="wall_{i}">
        <pose>{cx:.3f} {cy:.3f} {wall_height / 2} 0 0 0</pose>
        <collision name="c">{geom}</collision>
        <visual name="v">{geom}
          <material><ambient>0.55 0.52 0.48 1</ambient><diffuse>0.7 0.66 0.6 1</diffuse></material>
        </visual>
      </link>"""
        )
    gx, gy = ((maze.goal[0] + 0.5) * cell_size, (maze.goal[1] + 0.5) * cell_size)
    links.append(
        f"""      <link name="goal_marker">
        <pose>{gx:.3f} {gy:.3f} 0.01 0 0 0</pose>
        <visual name="v">
          <geometry><cylinder><radius>{cell_size * 0.35:.3f}</radius><length>0.02</length></cylinder></geometry>
          <material><ambient>0.1 0.8 0.2 1</ambient><diffuse>0.1 0.8 0.2 1</diffuse><emissive>0.05 0.4 0.1 1</emissive></material>
        </visual>
      </link>"""
    )
    return '    <model name="maze">\n      <static>true</static>\n' + "\n".join(links) + "\n    </model>"
