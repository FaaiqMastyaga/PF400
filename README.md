# PF400 Advanced Motion Control Framework

This repository provides a robust, Python-based framework for controlling the **PF400 SCARA Robot** through its TCP/IP client interface. It emphasizes advanced motion planning by incorporating custom velocity profiles for smooth and jerk-limited trajectories, along with kinematic and safety features.

## 🌟 Key Features

* **Custom Motion Profiles:** Implement various acceleration profiles, including Zero-Vibration (ZV) derivatives and standard Trapezoidal profiles.
* **Kinematics:** Includes Forward Kinematics (FK) and Inverse Kinematics (IK) for Cartesian-to-Joint and Joint-to-Cartesian conversions, handling both elbow-up and elbow-down configurations.
* **Synchronized Motion:** Plans and synchronizes joint trajectories to ensure the fastest joint (or Cartesian path) dictates the total move time.
* **Path Planning & Safety:** Implements high-level move commands (`move_to_cartesian_pos`, `move_to_joint_pos`) with collision checking against predefined forbidden zones.
* **Active Orientation Control:** Supports dynamically adjusting the tool's yaw angle during translational moves to maintain a specified orientation relative to the path (e.g., always perpendicular to the direction of motion).
* **TCP Client:** A low-level TCP client handles direct communication with the robot controller.

## 📂 File Structure

| File Name | Description |
| :--- | :--- |
| `PF400.py` | The main class for the robot. Implements Kinematics, Jacobian, safety checks, motion planning logic, and high-level movement methods (`move_to_cartesian_pos`, `move_to_joint_pos`). |
| `VelocityProfile.py` | Defines the abstract `VelocityProfile` class and concrete implementations: `TrapezoidalProfile`, `ZVProfile` (Zero-Vibration), and `ModifiedZVProfile` (multi-step trapezoidal). Includes profile generation, simulation, and normalization logic.|
| `tcstcpclient.py` | A low-level TCP client that interfaces with the PF400 controller using commands like `wherej`, `movej`, and `setvel`. |
| `State.py` | Data structure definitions for robot state, including `CartesianPos`, `JointPos`, `CartesianVel`, and `JointVel`. Includes helper methods for degree/radian conversion.|
| `scaramotion.py` | An example script demonstrating how to initialize the robot, select a velocity profile, and execute a sequence of linear Cartesian moves. |

## 🚀 Usage Example

The following is an excerpt from `scaramotion.py` demonstrating a simple move using a `ModifiedZVProfile` with linear interpolation:

```python
from PF400 import PF400
from State import CartesianPos
from VelocityProfile import ModifiedZVProfile
import numpy as np
from time import sleep

# Initialize robot (IP should be updated for a real robot)
robot = PF400(ip="192.168.0.247", port=10100, sim=True) # Set sim=False for physical robot
robot.open()
robot.attach(True)

# Define the motion profile
profile_generator = ModifiedZVProfile(
    max_velocity=100, # Max joint velocity in rad/s
    max_acceleration=100
)

# Target list
target_pos_list = [
    [CartesianPos(x=100, y=-200, yaw=np.deg2rad(0)), False], # End-effector target
    [CartesianPos(x=100, y=100, yaw=np.deg2rad(0)), False],
]

try:
    for target_pos, is_tool in target_pos_list:
        robot.move_to_cartesian_pos(
            target_pos=target_pos,
            profile_generator=profile_generator,
            is_tool=is_tool,
            is_linear=True,       # Force a straight-line move in Cartesian space
            active_orient=False,  # Disable dynamic tool orientation
            time_step=0.01
        )
        print(f"Current Position: {robot.get_cartesian_pos()}")
        sleep(0.5)

except KeyboardInterrupt:
    robot.set_joint_vel(JointVel())
    robot.set_vel_mode(False)
    print("Movement interrupted.")

finally:
    robot.close()
    print("Connection closed. Sequence finished.")