from PF400_v2 import *
from State import *
from VelocityProfile import *
from time import sleep
from matplotlib import pyplot as plt
import numpy as np

robot = PF400("192.168.0.247", 10100)
robot.open()

profile_generator = ModifiedZVProfile(
    max_velocity=10,
    max_acceleration=10
)

if __name__ == "__main__":  
    target_pos_list = [
        # [CartesianPos(x=100, y=200, yaw=np.deg2rad(-60)), False],
        # [CartesianPos(x=50, y=300, yaw=np.deg2rad(210)), False],
        # [CartesianPos(x=200, y=200, yaw=np.deg2rad(30)), False],
        # [CartesianPos(x=300, y=100, yaw=np.deg2rad(-180)), False],
        # [CartesianPos(x=100, y=-200, yaw=np.deg2rad(0)), False],
        # [CartesianPos(x=100, y=-200, yaw=np.deg2rad(0)), False],
        [CartesianPos(x=100, y=-200, yaw=np.deg2rad(0)), False],
        [CartesianPos(x=100, y=100, yaw=np.deg2rad(0)), False],
        # [CartesianPos(x=100, y=-200, yaw=np.deg2rad(0)), False],
        # [CartesianPos(x=200, y=-200, yaw=np.deg2rad(0)), False],
    ]

    try:
        robot.attach(True)

        for target_pos, is_tool in target_pos_list:
            robot.move_to_cartesian_pos(
                target_pos=target_pos,
                profile_generator=profile_generator,
                is_tool=is_tool,
                is_linear=True,
                active_orient=False,
                time_step=0.01
            )
            print(f"current_pos: {robot.get_cartesian_pos()}")
            sleep(0.5)

    except KeyboardInterrupt:
        robot.set_joint_vel(JointVel())
        robot.set_vel_mode(False)
        print(f"Keyboard Interrupt, velocity control stopped")
    
    finally:
        robot.set_joint_vel(JointVel())
        robot.set_vel_mode(False)
        print(f"")
        print(f"Sequence finish, velocity control stopped")