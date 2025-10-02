from tcstcpclient import *
from State import *
from VelocityProfile import *

import numpy as np
import matplotlib.pyplot as plt
import copy
import time
from matplotlib.patches import Rectangle, Circle
from typing import List
from enum import Enum

class RobotKinematicsError(Exception):
  """Base exception for robot kinematic errors."""
  pass

class UnreachablePositionError(RobotKinematicsError):
  """Raised when a target Cartesian position is outside the robot's workspace."""
  pass

class InvalidConfigurationError(RobotKinematicsError):
  """Raised when a position requires a joint configuration outside of its limits."""
  pass

class MoveType(Enum):
  """Defines the interpolation method for a Cartesian move."""
  LINEAR = "linear" # Straight-line path for the tool
  JOINT = "joint"   # Fastest path, moves joints directly (curved tool path)

class PF400(TcsTcpClient):
  # done
  def __init__(self, 
    ip: str = "192.168.0.247", 
    port: int = 10100, 
    L1: float = 0.0, 
    L2: float = 225.0, 
    L3: float = 210.0, 
    L4: float = 162.0, 
    sim: bool = False
  ):
    self.is_sim = sim
    if not sim:
      super().__init__(ip, port)
    self.L1 = L1 # mm
    self.L2 = L2 # mm
    self.L3 = L3 # mm
    self.L4 = L4 # mm

    # --- JOINT CONSTRAINTS (in radians) ---
    self.j1_lim = (70, 400)
    self.j2_lim = (-np.deg2rad(90), np.deg2rad(90))
    self.j3_lim = (np.deg2rad(15), np.deg2rad(345))
    self.j4_lim = (-np.deg2rad(360), np.deg2rad(360))
    self.j5_lim = (71, 130)

    # --- State Variables ---
    self.joint_pos = JointPos()
    self.joint_vel = JointVel()
    self.cartesian_pos = CartesianPos()

    # --- Safety Zone Definition ---
    self.j3_safety_threshold = np.deg2rad(5) 
    offset = 120.0
    self.forbidden_circle_params = {'center': (-offset, 0.0), 'radius': offset}
    self.forbidden_rect_params = {'xy': (-4*offset, -offset), 'width': 3*offset, 'height': 2*offset}

    # --- For plotting ---
    self._fig, self._ax = None, None
    self._vel_fig, self._vel_axs = None, None # Figure for velocity plots
    self._max_reach = self.L1 + self.L2 + self.L3 + 175
    self.gripper_offset = 90.0
    self.current_target_for_plotting = None # Store only the current target for visualization

    # --- For data logging ---
    self.history = []

  # done
  def _enforce_joint_limits(self, q: JointPos) -> JointPos:
    """Clamps a joint position to its defined limits and warns if changed."""
    clamped_j1 = np.clip(q.j1, self.j1_lim[0], self.j1_lim[1])
    clamped_j2 = np.clip(q.j2, self.j2_lim[0], self.j2_lim[1])
    clamped_j3 = np.clip(q.j3, self.j3_lim[0], self.j3_lim[1])
    clamped_j4 = np.clip(q.j4, self.j4_lim[0], self.j4_lim[1])
    clamped_j5 = np.clip(q.j5, self.j5_lim[0], self.j5_lim[1])

    if not np.isclose(q.j1, clamped_j1):
      print(f"⚠️ WARNING: Joint 1 target ({np.rad2deg(q.j1):.1f}°) clamped to {np.rad2deg(clamped_j1):.1f}°.")
    if not np.isclose(q.j2, clamped_j2):
      print(f"⚠️ WARNING: Joint 2 target ({np.rad2deg(q.j2):.1f}°) clamped to {np.rad2deg(clamped_j2):.1f}°.")
    if not np.isclose(q.j3, clamped_j3):
      print(f"⚠️ WARNING: Joint 3 target ({np.rad2deg(q.j3):.1f}°) clamped to {np.rad2deg(clamped_j3):.1f}°.")
    if not np.isclose(q.j4, clamped_j4):
      print(f"⚠️ WARNING: Joint 4 target ({np.rad2deg(q.j4):.1f}°) clamped to {np.rad2deg(clamped_j4):.1f}°.")
    if not np.isclose(q.j5, clamped_j5):
      print(f"⚠️ WARNING: Joint 5 target ({np.rad2deg(q.j5):.1f}°) clamped to {np.rad2deg(clamped_j5):.1f}°.")

    return JointPos(j1=clamped_j1, j2=clamped_j2, j3=clamped_j3, j4=clamped_j4, j5=clamped_j5)

  # done
  def is_valid_config(self, q: JointPos) -> bool:
    """Checks if a joint configuration is within limits."""
    # Normalize j3 for checking if it's negative
    j3_to_check = q.j3
    if j3_to_check < self.j3_lim[0]:
      j3_to_check += 2 * np.pi

    valid_j1 = self.j1_lim[0] <= q.j1 <= self.j1_lim[1]
    valid_j2 = self.j2_lim[0] <= q.j2 <= self.j2_lim[1]
    valid_j3 = self.j3_lim[0] <= j3_to_check <= self.j3_lim[1]
    valid_j4 = self.j4_lim[0] <= q.j4 <= self.j4_lim[1]
    valid_j5 = self.j5_lim[0] <= q.j5 <= self.j5_lim[1]
    return valid_j2 and valid_j3 and valid_j4

  # done
  def calc_fk(self, q: JointPos) -> CartesianPos:
    """Forward Kinematics: Calculates Cartesian position from joint angles."""
    theta1, theta2, theta3 = q.j2, q.j3, q.j4
    c1, s1 = np.cos(theta1), np.sin(theta1)
    c12 = np.cos(theta1 + theta2)
    s12 = np.sin(theta1 + theta2)
    
    xe = self.L1 + self.L2 * c1 + self.L3 * c12
    ye = self.L2 * s1 + self.L3 * s12
    ze = q.j1
    thetae = theta1 + theta2 + theta3
    
    return CartesianPos(x=xe, y=ye, z=ze, yaw=thetae)

  # done
  def calc_ik(self, pos: CartesianPos) -> JointPos:
    """
    Calculates IK, trying both elbow-down and elbow-up solutions if the first
    is outside joint limits.
    """
    xe, ye, ze, thetae = pos.x, pos.y, pos.z, pos.yaw
    dist_sq = (xe - self.L1)**2 + ye**2
    
    if not ((self.L2 - self.L3)**2 <= dist_sq <= (self.L2 + self.L3)**2):
      raise UnreachablePositionError(f"Target ({xe:.1f}, {ye:.1f}) is unreachable.")
    
    cos_theta2 = np.clip((dist_sq - self.L2**2 - self.L3**2) / (2 * self.L2 * self.L3), -1.0, 1.0)

    # Solution 1: Elbow-down (principal solution)
    theta2_sol1 = np.arccos(cos_theta2)
    # Solution 2: Elbow-up (alternative solution)
    theta2_sol2 = 2*np.pi-np.arccos(cos_theta2)

    for i, theta2 in enumerate([theta2_sol1, theta2_sol2]):
      # Recalculate dependencies for EACH potential theta2
      s2, c2 = np.sin(theta2), np.cos(theta2)
      k1 = self.L2 + self.L3 * c2
      k2 = self.L3 * s2
      
      theta1 = np.arctan2(ye, xe - self.L1) - np.arctan2(k2, k1)
      theta3 = thetae - theta1 - theta2
      
      solution = JointPos(j1=ze, j2=theta1, j3=theta2, j4=theta3)
      
      if self.is_valid_config(solution):
        elbow_config = "elbow-down" if i == 0 else "elbow-up"
        print(f"INFO: Found valid IK solution with {elbow_config} configuration.")
        
        if solution.j3 < 0:
          solution.j3 += 2 * np.pi
        return solution

    raise InvalidConfigurationError(f"Both elbow-up and elbow-down solutions are outside joint limits.")

  # done
  def calc_jcb(self, q: JointPos) -> np.ndarray:
    theta1, theta2 = q.j2, q.j3
    s1 = np.sin(theta1)
    c1 = np.cos(theta1)
    s12 = np.sin(theta1 + theta2)
    c12 = np.cos(theta1 + theta2)

    j21 = -self.L2 * s1 - self.L3 * s12
    j22 = -self.L3 * s12
    j31 = self.L2 * c1 + self.L3 * c12
    j32 = self.L3 * c12
    
    # Jacobian relates joint velocities to Cartesian velocities [x_dot, y_dot, yaw_dot]
    return np.array([
      [j21, j22, 0, 0],
      [j31, j32, 0, 0],
      [  1,   1, 1, 0],
      [  0,   0, 0, 1]
    ])

  # done
  def calc_cartesian_vel(self, q: JointPos, q_dot: JointVel) -> CartesianVel:
    """Calculates Cartesian velocity from joint velocities via the Jacobian."""
    J = self.calc_jcb(q)
    v_joint = np.array([q_dot.j2, q_dot.j3, q_dot.j4, q_dot.j1])
    v_cartesian_vec = J @ v_joint
    return CartesianVel(x=v_cartesian_vec[0], y=v_cartesian_vec[1], yaw=v_cartesian_vec[2], z=v_cartesian_vec[3])

  # done
  def calc_joint_vel(self, current_q: JointPos, desired_cartesian_vel: CartesianVel) -> JointVel:
    """
    Calculates the required joint velocities to achieve a desired Cartesian velocity.
    """
    # If the desired velocity is zero, return zero joint velocities
    if np.allclose([desired_cartesian_vel.x, desired_cartesian_vel.y, desired_cartesian_vel.yaw, desired_cartesian_vel.z], 0):
      return JointVel()

    # Get the Jacobian matrix for the current robot configuration
    J = self.calc_jcb(current_q)
    
    # Convert the desired cartesian velocity to a numpy vector
    v_cartesian = np.array([desired_cartesian_vel.x, desired_cartesian_vel.y, desired_cartesian_vel.yaw, desired_cartesian_vel.z])
    
    try:
      # Solve the linear system J * q_dot = v_cartesian for q_dot
      # Using pseudo-inverse (pinv) is more robust against singularities
      J_inv = np.linalg.pinv(J)
      q_dot = J_inv @ v_cartesian
      return JointVel(j1=q_dot[3], j2=q_dot[0], j3=q_dot[1], j4=q_dot[2])
    except np.linalg.LinAlgError:
      print("⚠️ WARNING: Jacobian is singular. Cannot calculate joint velocities.")
      return JointVel()

  def tick(self, dt: float):
      """Updates the robot's state over a small time step 'dt'."""
      self.joint_pos.j2 += self.joint_vel.j2 * dt
      self.joint_pos.j3 += self.joint_vel.j3 * dt
      self.joint_pos.j4 += self.joint_vel.j4 * dt
      self.cartesian_pos = self.calc_fk(self.joint_pos)

  # done
  def _get_velocity_at_time(self, profile: List[dict], t: float) -> float:
    """Linearly interpolates velocity from a profile at a given time t."""
    if not profile or t < profile[0]['time']:
      return 0.0
    if t >= profile[-1]['time']:
      return 0.0 # Motion is finished

    for i in range(len(profile) - 1):
      p1 = profile[i]
      p2 = profile[i+1]
      if p1['time'] <= t < p2['time']:
        time_diff = p2['time'] - p1['time']
        if time_diff < 1e-6: return p1['velocity']
        weight = (t - p1['time']) / time_diff
        return p1['velocity'] * (1 - weight) + p2['velocity'] * weight
    
    return 0.0

  # done
  def _plan_synchronized_profiles(self, deltas, profile_generator, dt):
    """Helper to generate and synchronize motion profiles for all joints."""
    initial_profiles = {
      'j2': profile_generator.generate(abs(deltas.j2), dt=dt),
      'j3': profile_generator.generate(abs(deltas.j3), dt=dt),
      'j4': profile_generator.generate(abs(deltas.j4), dt=dt)
    }
    t_sync = max(p[-1]['time'] for p in initial_profiles.values() if p) if any(initial_profiles.values()) else 0
    final_profiles = {'t_sync': t_sync}
    for name, profile in initial_profiles.items():
      if not profile or not profile[-1]['time'] > 0:
        final_profiles[name] = []
        continue
      t_joint = profile[-1]['time']
      if 0 < t_joint < t_sync:
        scale = t_sync / t_joint
        final_profiles[name] = [{'time': p['time'] * scale, 'velocity': p['velocity'] / scale} for p in profile]
      else:
        final_profiles[name] = profile
    return final_profiles

  # done
  def _get_critical_points(self, q: JointPos) -> List[CartesianPos]:
    """Calculates the positions of all critical points of the arm for collision checking."""
    # Elbow position
    elbow_x = self.L1 + self.L2 * np.cos(q.j2)
    elbow_y = self.L2 * np.sin(q.j2)
    
    # End-effector and Tool position
    end_effector_pos = self.calc_fk(q)
    c, s = np.cos(end_effector_pos.yaw), np.sin(end_effector_pos.yaw)
    tool_x = end_effector_pos.x + self.L4 * c
    tool_y = end_effector_pos.y + self.L4 * s
    
    return [
      CartesianPos(x=elbow_x, y=elbow_y),
      end_effector_pos,
      CartesianPos(x=tool_x, y=tool_y)
    ]

  # done
  def _is_in_forbidden_region(self, pos: CartesianPos) -> bool:
    """Checks if a given Cartesian position is inside the complex forbidden zone."""
    # Check against circle
    c_params = self.forbidden_circle_params
    dist_sq = (pos.x - c_params['center'][0])**2 + (pos.y - c_params['center'][1])**2
    in_circle = dist_sq < c_params['radius']**2

    # Check against rectangle
    r_params = self.forbidden_rect_params
    xmin = r_params['xy'][0]
    xmax = r_params['xy'][0] + r_params['width']
    ymin = r_params['xy'][1]
    ymax = r_params['xy'][1] + r_params['height']
    in_rect = (xmin <= pos.x <= xmax) and (ymin <= pos.y <= ymax)

    return in_circle or in_rect

  # done
  def _check_trajectory_for_collision(self, target_joint_pos: JointPos, profile_generator: VelocityProfile, time_step: float) -> bool:
    """
    Performs a virtual simulation of a joint move to check for collisions.
    Returns True if the path is safe, False otherwise.
    """
    start_pos_joint = self.get_joint_pos()
    deltas = JointPos(
      j2=target_joint_pos.j2 - start_pos_joint.j2,
      j3=target_joint_pos.j3 - start_pos_joint.j3,
      j4=np.arctan2(np.sin(target_joint_pos.j4 - start_pos_joint.j4), np.cos(target_joint_pos.j4 - start_pos_joint.j4))
    )
    profiles = self._plan_synchronized_profiles(deltas, profile_generator, time_step)
    t_sync = profiles.pop('t_sync', 0)
    if t_sync <= 0: return True

    temp_joint_pos = copy.deepcopy(start_pos_joint)
    for t in np.arange(0, t_sync, time_step):
      v_j2 = self._get_velocity_at_time(profiles['j2'], t) * np.sign(deltas.j2)
      v_j3 = self._get_velocity_at_time(profiles['j3'], t) * np.sign(deltas.j3)
      v_j4 = self._get_velocity_at_time(profiles['j4'], t) * np.sign(deltas.j4)
      
      temp_joint_pos.j2 += v_j2 * time_step
      temp_joint_pos.j3 += v_j3 * time_step
      temp_joint_pos.j4 += v_j4 * time_step

      critical_points = self._get_critical_points(temp_joint_pos)
      for point in critical_points:
        if self._is_in_forbidden_region(point):
          return False # Collision detected for one of the points
  
    return True

  # done
  def _pre_rotate_for_move(self, target_pos, profile_generator, time_step, is_linear):
    print("INFO: Calculating predictive orientation...")
    start_pos_cart = self.get_cartesian_pos()
    start_pos_joint = self.get_joint_pos()
    
    # --- VIRTUAL PATH GENERATION ---
    virtual_path_data = [] # List of tuples: (JointPos, CartesianPos)
    
    if is_linear:
      final_cart_target = target_pos
      num_steps = 100
      for i in range(num_steps + 1):
        ratio = i / num_steps
        x = start_pos_cart.x + (final_cart_target.x - start_pos_cart.x) * ratio
        y = start_pos_cart.y + (final_cart_target.y - start_pos_cart.y) * ratio
        try:
          temp_target = CartesianPos(x=x, y=y, yaw=start_pos_cart.yaw)
          joint_pos = self.calc_ik(temp_target)
          virtual_path_data.append((joint_pos, CartesianPos(x=x, y=y)))
        except RobotKinematicsError:
          continue 
    else:
      final_cart_target = self.calc_fk(target_pos)
      deltas = JointPos(
        j2=target_pos.j2 - start_pos_joint.j2,
        j3=target_pos.j3 - start_pos_joint.j3,
        j4=0
      )
      profiles = self._plan_synchronized_profiles(deltas, profile_generator, time_step)
      t_sync = profiles.pop('t_sync', 0)
      if t_sync <= 0: return 0.0
      
      temp_joint_pos = copy.deepcopy(start_pos_joint)
      for t in np.arange(0, t_sync, time_step):
        v_j2 = self._get_velocity_at_time(profiles['j2'], t) * np.sign(deltas.j2)
        v_j3 = self._get_velocity_at_time(profiles['j3'], t) * np.sign(deltas.j3)
        temp_joint_pos.j2 += v_j2 * time_step
        temp_joint_pos.j3 += v_j3 * time_step
        cart_pos = self.calc_fk(temp_joint_pos)
        virtual_path_data.append((copy.deepcopy(temp_joint_pos), cart_pos))

    # --- SIMULATE AND COUNT UNSAFE MOMENTS FOR EACH SCENARIO ---
    unsafe_counts = {np.pi/2: 0, -np.pi/2: 0}

    for offset in unsafe_counts.keys():
      for i in range(len(virtual_path_data) - 1):
        current_joint_pos, current_cart_pos = virtual_path_data[i]
        _, next_cart_pos = virtual_path_data[i+1]

        if abs(abs(current_joint_pos.j3) - np.pi) < self.j3_safety_threshold:
          instant_move_angle = np.arctan2(next_cart_pos.y - current_cart_pos.y, next_cart_pos.x - current_cart_pos.x)
          predicted_yaw = instant_move_angle + offset
          outward_angle = np.arctan2(current_cart_pos.y, current_cart_pos.x)
          error = abs(np.arctan2(np.sin(predicted_yaw - outward_angle), np.cos(predicted_yaw - outward_angle)))
          if error > np.pi / 2:
            unsafe_counts[offset] += 1

    # --- CHOOSE THE SAFEST OFFSET ---
    chosen_offset = np.pi/2 if unsafe_counts[np.pi/2] <= unsafe_counts[-np.pi/2] else -np.pi/2
    
    if unsafe_counts[np.pi/2] == unsafe_counts[-np.pi/2]:
      overall_move_angle = np.arctan2(final_cart_target.y - start_pos_cart.y, final_cart_target.x - start_pos_cart.x)
      option1_target = overall_move_angle + np.pi/2
      option2_target = overall_move_angle - np.pi/2
      err1 = abs(np.arctan2(np.sin(option1_target - start_pos_cart.yaw), np.cos(option1_target - start_pos_cart.yaw)))
      err2 = abs(np.arctan2(np.sin(option2_target - start_pos_cart.yaw), np.cos(option2_target - start_pos_cart.yaw)))
      chosen_offset = np.pi/2 if err1 <= err2 else -np.pi/2

    # --- PERFORM PRE-ROTATION ---
    if is_linear:
      initial_move_angle = np.arctan2(final_cart_target.y - start_pos_cart.y, final_cart_target.x - start_pos_cart.x)
    else: # JOINT
      if len(virtual_path_data) > 1:
        p0_cart = virtual_path_data[0][1]
        p1_cart = virtual_path_data[1][1]
        initial_move_angle = np.arctan2(p1_cart.y - p0_cart.y, p1_cart.x - p0_cart.x)
      else: # Fallback for very short moves
        initial_move_angle = np.arctan2(final_cart_target.y - start_pos_cart.y, final_cart_target.x - start_pos_cart.x)

    target_yaw_for_move = initial_move_angle + chosen_offset
    
    # Check if the required rotation is negligible to avoid wasting time
    rotation_needed = abs(np.arctan2(np.sin(target_yaw_for_move - start_pos_cart.yaw), np.cos(target_yaw_for_move - start_pos_cart.yaw)))
    rotation_threshold = np.deg2rad(5) # Tolerance of 0.5 degrees

    if rotation_needed < rotation_threshold:
      print("INFO: Pre-rotation skipped, angle already within tolerance.")
      return chosen_offset

    print(f"INFO: Pre-rotating to {np.rad2deg(target_yaw_for_move):.1f}° (predictive choice)")
    pre_rotate_cart_pos = CartesianPos(x=start_pos_cart.x, y=start_pos_cart.y, yaw=target_yaw_for_move)
    try:
      pre_rotate_joint_pos = self.calc_ik(pre_rotate_cart_pos)
      
      is_safe = self._check_trajectory_for_collision(pre_rotate_joint_pos, profile_generator, time_step)
      if not is_safe: chosen_offset += np.pi
      target_yaw_for_move = initial_move_angle + chosen_offset
      pre_rotate_cart_pos = CartesianPos(x=start_pos_cart.x, y=start_pos_cart.y, yaw=target_yaw_for_move)
      pre_rotate_joint_pos = self.calc_ik(pre_rotate_cart_pos)
      self._execute_joint_move(target_pos=pre_rotate_joint_pos, profile_generator=profile_generator, active_orient=False, time_step=time_step)
      # self._execute_joint_move_position_control(target_pos=pre_rotate_joint_pos, profile_generator=profile_generator, active_orient=False, time_step=time_step)

    except RobotKinematicsError as e:
      print(f"⚠️ WARNING: Could not perform pre-rotation. Skipping. Reason: {e}")

    return chosen_offset

  def _execute_joint_move(self, 
    target_pos: JointPos, 
    profile_generator: VelocityProfile,
    active_orient: bool = False,
    time_step: float = 0.01,
    plot_velocity: bool = False,
    _static_orient_offset: float = None
  ):
    """
    The 'engine' of a joint move. Executes the motion from current to target
    without any safety checks.
    """
    start_pos = self.get_joint_pos()
    valid_target_pos = self._enforce_joint_limits(target_pos)
    deltas = JointPos(
      j2=valid_target_pos.j2 - start_pos.j2,
      j3=valid_target_pos.j3 - start_pos.j3,
      j4=np.arctan2(np.sin(valid_target_pos.j4 - start_pos.j4), np.cos(valid_target_pos.j4 - start_pos.j4))
    )
    final_profiles = self._plan_synchronized_profiles(deltas, profile_generator, time_step)
    t_sync = final_profiles.pop('t_sync', 0)

    if t_sync <= 0:
      return

    velocity_profile = []
    self.history = []
    path_history = []
    for t in np.arange(0, t_sync + time_step, time_step):
      v_j2 = self._get_velocity_at_time(final_profiles['j2'], t) * np.sign(deltas.j2)
      v_j3 = self._get_velocity_at_time(final_profiles['j3'], t) * np.sign(deltas.j3)
      
      if active_orient and _static_orient_offset is not None:
        temp_cart_vel = self.calc_cartesian_vel(self.joint_pos, JointVel(j2=v_j2, j3=v_j3, j4=0))
        if np.hypot(temp_cart_vel.x, temp_cart_vel.y) > 1.0:
          move_angle = np.arctan2(temp_cart_vel.y, temp_cart_vel.x)
          target_yaw = move_angle + _static_orient_offset
          yaw_error = np.arctan2(np.sin(target_yaw - self.cartesian_pos.yaw), np.cos(target_yaw - self.cartesian_pos.yaw))
          kp_yaw = 10.0
          desired_yaw_velocity = yaw_error * kp_yaw
          v_j4 = desired_yaw_velocity - v_j2 - v_j3
        else: v_j4 = 0
      else:
        v_j4 = self._get_velocity_at_time(final_profiles['j4'], t) * np.sign(deltas.j4)

      self.joint_vel = JointVel(j2=v_j2, j3=v_j3, j4=v_j4)
      self.tick(time_step)
      cart_vel = self.calc_cartesian_vel(self.joint_pos, self.joint_vel)
      resultant_vel = np.sqrt(cart_vel.x**2 + cart_vel.y**2)
      velocity_profile.append(self.joint_vel)

      self.history.append({'t': t, 'vj2': v_j2, 'vj3': v_j3, 'vj4': v_j4, 'v_cart': resultant_vel})
      path_history.append((self.cartesian_pos.x, self.cartesian_pos.y))
      # self._update_plot(path_history, f"Synchronized Joint Move (t={t:.2f}s)")
      if plot_velocity: 
        self._update_velocity_plot(t_sync)

    self.joint_vel = JointVel()
    velocity_profile.append(self.joint_vel)
    self._move_joint_trajectory(velocity_profile, time_step)

  def _execute_joint_move_position_control(self, 
      target_pos: JointPos, 
      profile_generator: VelocityProfile,
      active_orient: bool = False,
      time_step: float = 0.01,
      plot_velocity: bool = False,
      _static_orient_offset: float = None
    ):
      """
      Executes a joint move using position-based control, with optional active orientation.
      """
      self.set_vel_mode(True)
      start_pos = self.get_joint_pos()
      
      # Simple P-controller gains
      kp_j2 = 1
      kp_j3 = 1
      kp_j4 = 1
      kp_yaw = 1.0  # Proportional gain for yaw control
      
      epsilon = 0.1  # Tolerance for stopping (in radians)
      
      # Store history for plotting
      self.history = []
      
      while True:
          current_pos = self.get_joint_pos()
          current_yaw = self.get_cartesian_pos().yaw
          
          # Calculate position error for translational joints (J2, J3)
          delta_j2 = target_pos.j2 - current_pos.j2
          delta_j3 = target_pos.j3 - current_pos.j3
          
          # Calculate velocity for J2 and J3
          v_j2 = kp_j2 * delta_j2
          v_j3 = kp_j3 * delta_j3
          
          # Calculate yaw velocity for J4
          v_j4 = 0
          if active_orient and _static_orient_offset is not None:
              # Calculate the current end-effector velocity without J4
              temp_cart_vel = self.calc_cartesian_vel(current_pos, JointVel(j2=v_j2, j3=v_j3, j4=0))
              if np.hypot(temp_cart_vel.x, temp_cart_vel.y) > 1.0:
                  move_angle = np.arctan2(temp_cart_vel.y, temp_cart_vel.x)
                  target_yaw = move_angle + _static_orient_offset
                  yaw_error = np.arctan2(np.sin(target_yaw - current_yaw), np.cos(target_yaw - current_yaw))
                  desired_yaw_velocity = yaw_error * kp_yaw
                  v_j4 = desired_yaw_velocity - v_j2 - v_j3
              else:
                  # If translational velocity is negligible, simply rotate to the final target yaw
                  yaw_error = np.arctan2(np.sin(target_pos.yaw - current_yaw), np.cos(target_pos.yaw - current_yaw))
                  v_j4 = kp_yaw * yaw_error
          else:
              # If active orient is not enabled, use proportional control to reach the target yaw
              delta_j4 = np.arctan2(np.sin(target_pos.j4 - current_pos.j4), np.cos(target_pos.j4 - current_pos.j4))
              v_j4 = kp_j4 * delta_j4
          
          # Limit velocities to avoid instability
          max_vel = np.deg2rad(100)
          v_j2 = np.clip(v_j2, -max_vel, max_vel)
          v_j3 = np.clip(v_j3, -max_vel, max_vel)
          v_j4 = np.clip(v_j4, -max_vel, max_vel)

          # Check if close enough to stop
          if abs(delta_j2) < epsilon and abs(delta_j3) < epsilon and abs(v_j4) < np.deg2rad(5):
              print("INFO: Target position reached.")
              break
          
          self.joint_vel = JointVel(j2=v_j2, j3=v_j3, j4=v_j4)
          self.joint_vel = self.joint_vel.to_deg() * 2.65 # calibrate
          self.set_joint_vel(self.joint_vel)
          
          # For plotting/logging
          self.tick(time_step)
          cart_vel = self.calc_cartesian_vel(self.joint_pos, self.joint_vel)
          resultant_vel = np.sqrt(cart_vel.x**2 + cart_vel.y**2)
          self.history.append({
              't': time.time(),
              'vj2': v_j2, 'vj3': v_j3, 'vj4': v_j4,
              'v_cart': resultant_vel
          })
          
          time.sleep(time_step)
          
      # Stop the robot after the loop breaks
      self.set_joint_vel(JointVel())
      self.set_vel_mode(False)
      
  def _execute_tool_orientation_move(self, 
    target_yaw: float,
    profile_generator: VelocityProfile,
    time_step: float,
    plot_velocity: bool
  ):
    """
    Private helper to perform a coordinated rotation while keeping the TOOL TIP fixed.
    """
    print("INFO: Detected rotation-only move. Executing tool orientation move.")
    start_cart_pos = self.get_cartesian_pos()
    
    # Generate a profile for the yaw angle itself
    delta_yaw = np.arctan2(np.sin(target_yaw - start_cart_pos.yaw), np.cos(target_yaw - start_cart_pos.yaw))
    yaw_profile = profile_generator.generate(abs(delta_yaw), dt=time_step)
    t_total = yaw_profile[-1]['time'] if yaw_profile else 0
    
    if t_total <= 0:
      print("Rotation not required.")
      return

    velocity_profile = []
    self.history = []
    path_history = []
    
    current_yaw_val = start_cart_pos.yaw

    for t in np.arange(0, t_total + time_step, time_step):
      yaw_velocity = self._get_velocity_at_time(yaw_profile, t) * np.sign(delta_yaw)
      
      # Calculate required end-effector velocity to keep tool fixed
      current_s, current_c = np.sin(current_yaw_val), np.cos(current_yaw_val)
      vx = self.L4 * current_s * yaw_velocity
      vy = -self.L4 * current_c * yaw_velocity

      desired_cartesian_vel = CartesianVel(x=vx, y=vy, yaw=yaw_velocity)
      self.joint_vel = self.calc_joint_vel(self.joint_pos, desired_cartesian_vel)
      self.tick(time_step)

      current_yaw_val += yaw_velocity * time_step

      resultant_vel = np.hypot(vx, vy)
      velocity_profile.append(self.joint_vel)
      self.history.append({'t': t, 'vj2': self.joint_vel.j2, 'vj3': self.joint_vel.j3, 'vj4': self.joint_vel.j4, 'v_cart': resultant_vel})
      path_history.append((self.cartesian_pos.x, self.cartesian_pos.y))
      # self._update_plot(path_history, f"Tool Orientation Move (t={t:.2f}s)")
      if plot_velocity:
        self._update_velocity_plot(t_total)
    
    self.joint_vel = JointVel()
    velocity_profile.append(self.joint_vel)
    print("Tool orientation move complete.")

    self._move_joint_trajectory(velocity_profile, time_step)

  def _move_joint_trajectory(self, velocity_profile: List[JointVel], time_step: float):
    try:
      self.set_vel_mode(True)
      for velocity in velocity_profile:
        # calibrate velocity
        velocity_deg = velocity.to_deg()
        print(velocity_deg)
        velocity = 2.49*velocity_deg + 8.36e-05*velocity_deg**2

        # calibrate velocity
        # velocity = velocity.to_deg() * 2.65
        
        loop_start_time = time.time()
        self.set_joint_vel(velocity)
        
        # Maintain the loop rate
        elapsed = time.time() - loop_start_time
        if elapsed < time_step:
            time.sleep(time_step - elapsed)
            
      self.set_joint_vel(JointVel())
      self.set_vel_mode(False)

    except KeyboardInterrupt:
      self.set_joint_vel(JointVel())
      self.set_vel_mode(False)

  def move_to_joint_pos(self, 
    target_pos: JointPos, 
    profile_generator: VelocityProfile,
    active_orient: bool = False,
    time_step: float = 0.01,
    plot_velocity: bool = False
  ):
    """
    High-level planner for joint moves. Checks for safety and plans detours if necessary.
    """
    is_safe = self._check_trajectory_for_collision(target_pos, profile_generator, time_step)
    print(f"is_safe : {is_safe}")

    if is_safe:
      print(f"\nMoving to target joints (Direct)...")
      static_orient_offset = None
      if active_orient:
        static_orient_offset = self._pre_rotate_for_move(target_pos, profile_generator, time_step, is_linear=False)
      self._execute_joint_move(target_pos, profile_generator, active_orient, time_step, plot_velocity, static_orient_offset)
      # self._execute_joint_move_position_control(target_pos, profile_generator, active_orient, time_step, plot_velocity, static_orient_offset)
    else:
      print("⚠️ WARNING: Direct path collides with forbidden zone. Rerouting...")
      detour_pos = self.get_safe_detour_pos()
      
      print("INFO: Moving to safe detour point first...")
      # Leg 1: Move to the detour point. Active orient should be used if requested,
      # so it arrives oriented for the next move.
      static_orient_offset_leg1 = None
      if active_orient:
        # The pre-rotation should be calculated for the A -> C path
        static_orient_offset_leg1 = self._pre_rotate_for_move(detour_pos, profile_generator, time_step, is_linear=False)
      self._execute_joint_move(detour_pos, profile_generator, active_orient=active_orient, time_step=time_step, plot_velocity=plot_velocity, _static_orient_offset=static_orient_offset_leg1)
      # self._execute_joint_move_position_control(detour_pos, profile_generator, active_orient=active_orient, time_step=time_step, plot_velocity=plot_velocity, _static_orient_offset=static_orient_offset_leg1)
      
      print("INFO: Now moving from detour to final target...")
      static_orient_offset_leg2 = None
      if active_orient:
        # Re-calculate pre-rotation from the new starting point (the detour point) for the C -> B path
        static_orient_offset_leg2 = self._pre_rotate_for_move(target_pos, profile_generator, time_step, is_linear=False)
      self._execute_joint_move(target_pos, profile_generator, active_orient, time_step, plot_velocity, static_orient_offset_leg2)
      # self._execute_joint_move_position_control(target_pos, profile_generator, active_orient, time_step, plot_velocity, static_orient_offset_leg2)

    print("Movement sequence complete.")
    
  def move_to_cartesian_pos(self, 
    target_pos: CartesianPos, 
    profile_generator: VelocityProfile = TrapezoidalProfile(max_velocity=50, max_acceleration=100),
    is_tool: bool = False,
    is_linear: bool = False,
    active_orient: bool = True,
    time_step: float = 0.01,
    plot_velocity: bool = False
  ):
    """
    Moves the robot to a target Cartesian position.
    Can be a straight line (LINEAR) or joint-interpolated (JOINT) move.
    """
    self.current_target_for_plotting = (target_pos, is_tool)

    max_velocity = profile_generator.max_velocity
    max_acceleration = profile_generator.max_acceleration
    move_type = MoveType.LINEAR if is_linear else MoveType.JOINT

    start_pos_cart = self.get_cartesian_pos()
    c_start, s_start = np.cos(start_pos_cart.yaw), np.sin(start_pos_cart.yaw)
    current_tool_pos = CartesianPos(x=start_pos_cart.x + self.L4 * c_start, y=start_pos_cart.y + self.L4 * s_start, yaw=start_pos_cart.yaw)

    tool_target_pos = target_pos
    if not is_tool:
      c_target, s_target = np.cos(target_pos.yaw), np.sin(target_pos.yaw)
      tool_target_pos = CartesianPos(x=target_pos.x + self.L4 * c_target, y=target_pos.y + self.L4 * s_target, yaw=target_pos.yaw)
    
    c_tool_target, s_tool_target = np.cos(tool_target_pos.yaw), np.sin(tool_target_pos.yaw)
    end_effector_target_pos = CartesianPos(x=tool_target_pos.x - self.L4 * c_tool_target, y=tool_target_pos.y - self.L4 * s_tool_target, yaw=tool_target_pos.yaw)
    
    translation_dist = np.hypot(tool_target_pos.x - current_tool_pos.x, tool_target_pos.y - current_tool_pos.y)

    if translation_dist < 0.1: # Threshold for rotation-only move
      self._execute_tool_orientation_move(tool_target_pos.yaw, profile_generator, time_step, plot_velocity)
      return

    # --- PROCEED WITH TRANSLATIONAL MOVE ---
    print(f"\nPlanning '{move_type.value}' move to Cartesian target: x={target_pos.x:.1f}, y={target_pos.y:.1f}")
    
    if is_tool:
      xt, yt, yaw = target_pos.x, target_pos.y, target_pos.yaw
      
      xe = xt - self.L4 * np.cos(yaw)
      ye = yt - self.L4 * np.sin(yaw)
      target_pos = CartesianPos(x=xe, y=ye, yaw=yaw)
      print(f"INFO: Tool target ({xt:.1f}, {yt:.1f}) -> End-effector target ({xe:.1f}, {ye:.1f})")

    try:
      target_joint_pos = self.calc_ik(target_pos)
      final_critical_points = self._get_critical_points(target_joint_pos)
      for point in final_critical_points:
        if self._is_in_forbidden_region(point):
          print(f"❌ ERROR: Target position is inside the forbidden zone. Move cancelled.")
          return
    except (UnreachablePositionError, InvalidConfigurationError) as e:
      print(f"❌ ERROR: Could not plan move. Reason: {e}")
      return

    # --- BRANCHING LOGIC BASED ON MOVE TYPE ---
    if move_type == MoveType.JOINT:
      # For a joint move, we simply command a move to the solved IK position.
      # The velocity/acceleration limits are interpreted as JOINT speeds.
      self.move_to_joint_pos(
        target_pos=target_joint_pos,
        profile_generator=profile_generator,
        active_orient=active_orient,
        time_step=time_step
      )

    elif move_type == MoveType.LINEAR:
      static_orient_target = target_pos.yaw
      static_orient_offset = self._pre_rotate_for_move(target_pos, max_velocity, max_acceleration, profile_generator, time_step, is_linear=(move_type == MoveType.LINEAR))
      if active_orient:
        start_pos = self.get_cartesian_pos()
        delta_pos_xy = CartesianPos(x=target_pos.x - start_pos.x, y=target_pos.y - start_pos.y)
        linear_dist = np.hypot(delta_pos_xy.x, delta_pos_xy.y)
        direction_vec = np.array([delta_pos_xy.x, delta_pos_xy.y]) / linear_dist if linear_dist > 1e-6 else np.array([0,0])
        move_angle = np.arctan2(direction_vec[1], direction_vec[0])
        static_orient_target = move_angle + static_orient_offset
    
      start_pos_after_rot = self.get_cartesian_pos()
      delta_pos_final = CartesianPos(x=target_pos.x - start_pos_after_rot.x, y=target_pos.y - start_pos_after_rot.y)
      final_linear_dist = np.hypot(delta_pos_final.x, delta_pos_final.y)
      final_direction_vec = np.array([delta_pos_final.x, delta_pos_final.y]) / final_linear_dist if final_linear_dist > 1e-6 else np.array([0,0])
      profile_xy = profile_generator.generate(final_linear_dist, dt=time_step)
      t_total = profile_xy[-1]['time'] if profile_xy else 0

      if t_total <= 0:
        print("Linear translation not required.")
        return

      velocity_profile = []
      self.history = []
      path_history = []
      for t in np.arange(0, t_total + time_step, time_step):
        v_scalar = self._get_velocity_at_time(profile_xy, t)
        desired_vel_xy = v_scalar * final_direction_vec
        
        yaw_error = np.arctan2(np.sin(static_orient_target - self.cartesian_pos.yaw), np.cos(static_orient_target - self.cartesian_pos.yaw))
        yaw_velocity = yaw_error * 5.0
        
        desired_cartesian_vel = CartesianVel(x=desired_vel_xy[0], y=desired_vel_xy[1], yaw=yaw_velocity)
        self.joint_vel = self.calc_joint_vel(self.joint_pos, desired_cartesian_vel)
        self.tick(time_step)
        resultant_vel = np.hypot(desired_cartesian_vel.x, desired_cartesian_vel.y)
        velocity_profile.append(self.joint_vel)
        self.history.append({'t': t, 'vj2': self.joint_vel.j2, 'vj3': self.joint_vel.j3, 'vj4': self.joint_vel.j4, 'v_cart': resultant_vel})
        path_history.append((self.cartesian_pos.x, self.cartesian_pos.y))
        # self._update_plot(path_history, f"Cartesian Linear Move (t={t:.2f}s)")
        if plot_velocity:
          self._update_velocity_plot(t_total)
      self.joint_vel = JointVel()
      velocity_profile.append(self.joint_vel)
      self._move_joint_trajectory(velocity_profile, time_step)
      print("Movement complete.")

    if active_orient:
      print("INFO: Performing final post-rotation to target yaw...")
      final_pos_xy = self.get_cartesian_pos()
      post_rotate_target_cart = CartesianPos(x=final_pos_xy.x, y=final_pos_xy.y, yaw=target_pos.yaw)
      try:
        post_rotate_target_joint = self.calc_ik(post_rotate_target_cart)
        self.move_to_joint_pos(
          target_pos=post_rotate_target_joint,
          profile_generator=profile_generator,
          active_orient=False, # This is a simple rotation, not active orient
        )
        print("INFO: Post-rotation complete.")
      except RobotKinematicsError as e:
        print(f"⚠️ WARNING: Could not perform post-rotation. Reason: {e}")

  def get_safe_detour_pos(self) -> JointPos:
      """Returns a known-safe joint configuration to use as a detour."""
      return JointPos(j2=np.deg2rad(0), j3=np.deg2rad(180), j4=180)

  def get_safe_joint_pos(self) -> JointPos:
      """Returns a safe, known joint configuration."""
      return JointPos(j2=0.0, j3=np.pi, j4=np.pi)
  
  def get_safe_cartesian_pos(self) -> CartesianPos:
      """Returns a safe, known cartesian configuration."""
      return self.calc_fk(self.get_safe_joint_pos())
  
  def get_cartesian_pos(self, is_tool: bool = False):
    tool_pos = super().get_cartesian_pos()

    if not self.is_sim:
      tool_pos = tool_pos.to_rad()

    if is_tool:
      return tool_pos

    else:
      end_effector_pos = tool_pos
      end_effector_pos.x = tool_pos.x - self.L4 * np.cos(tool_pos.yaw)
      end_effector_pos.y = tool_pos.y - self.L4 * np.sin(tool_pos.yaw)
      return end_effector_pos

  def get_joint_pos(self):
    joint_pos = super().get_joint_pos()

    if not self.is_sim:
      joint_pos = joint_pos.to_rad()
    
    return joint_pos

  def _update_plot(self, path: list, title: str):
      if self._fig is None or not plt.fignum_exists(self._fig.number):
          self._fig, self._ax = plt.subplots(figsize=(8, 8))
          plt.ion()
          plt.show()
      self._ax.clear()
      
      q, pos = self.joint_pos, self.cartesian_pos
      
      # --- Gripper Visualization Logic ---
      # 1. Define gripper shape and offset
      gripper_width = 30
      gripper_finger_len = self.L4 - self.gripper_offset
      
      # 2. Calculate the base position of the gripper after the offset
      c, s = np.cos(pos.yaw), np.sin(pos.yaw)
      end_effector_pos = np.array([pos.x, pos.y])
      tool_pos = np.array([pos.x + self.L4*c, pos.y + self.L4*s])
      gripper_base_pos = end_effector_pos + self.gripper_offset * np.array([c, s])
      arm_base = (self.L1, 0)
      joint1_pos = (self.L1+self.L2*np.cos(q.j2), self.L2*np.sin(q.j2))

      # 3. Define gripper shape relative to its new base
      gripper_local_pts = np.array([
          [0, gripper_width / 2], [gripper_finger_len, gripper_width / 2], # Left finger
          [gripper_finger_len, -gripper_width / 2], [0, -gripper_width / 2]  # Right finger
      ])
      
      # 4. Rotate and translate gripper points to the world frame
      rot_matrix = np.array([[c, -s], [s, c]])
      gripper_world_pts = (rot_matrix @ gripper_local_pts.T).T + gripper_base_pos
      
      # --- Plotting ---
      # Plot arm links
      self._ax.plot([0, arm_base[0]], [0, arm_base[1]], 'gray', lw=5)
      self._ax.plot([arm_base[0], joint1_pos[0]], [arm_base[1], joint1_pos[1]], 'blue', lw=4)
      self._ax.plot([joint1_pos[0], pos.x], [joint1_pos[1], pos.y], 'green', lw=4)
      
      # Plot the new offset block
      self._ax.plot([pos.x, gripper_base_pos[0]], [pos.y, gripper_base_pos[1]], 'red', lw=5)

      # Plot the gripper shape
      self._ax.plot(gripper_world_pts[0:2, 0], gripper_world_pts[0:2, 1], 'red', lw=3)
      self._ax.plot(gripper_world_pts[2:4, 0], gripper_world_pts[2:4, 1], 'red', lw=3)
      self._ax.plot([gripper_world_pts[0,0], gripper_world_pts[3,0]], [gripper_world_pts[0,1], gripper_world_pts[3,1]], 'red', lw=3)
      
      forbidden_circle = Circle(xy=self.forbidden_circle_params['center'], radius=self.forbidden_circle_params['radius'], color='red', alpha=0.3, label='Forbidden Zone')
      forbidden_rect = Rectangle(**self.forbidden_rect_params, color='red', alpha=0.3)
      self._ax.add_patch(forbidden_circle)
      self._ax.add_patch(forbidden_rect)

      if path: self._ax.plot(*zip(*path), 'r--', label='Path', alpha=0.7)
      self._ax.plot(0, 0, 'ko')
      self._ax.plot(arm_base[0], arm_base[1], 'ko')
      self._ax.plot(joint1_pos[0], joint1_pos[1], 'bo')
      self._ax.plot(pos.x, pos.y, 'go')
      self._ax.plot(tool_pos[0], tool_pos[1], 'kx', markersize=4, label='Tool Center')
      
      if self.current_target_for_plotting:
          target_pos_viz, is_tool_viz = self.current_target_for_plotting
          
          tool_target_pos = target_pos_viz
          if not is_tool_viz:
              c, s = np.cos(target_pos_viz.yaw), np.sin(target_pos_viz.yaw)
              tool_target_pos = CartesianPos(x=target_pos_viz.x + self.L4*c, y=target_pos_viz.y + self.L4*s, yaw=target_pos_viz.yaw)

          self._ax.plot(tool_target_pos.x, tool_target_pos.y, 'x', color='gray', markersize=8, label='Current Tool Target' if 'Current Target' not in self._ax.get_legend_handles_labels()[1] else "")
          arrow_len = 50
          dx = arrow_len * np.cos(tool_target_pos.yaw)
          dy = arrow_len * np.sin(tool_target_pos.yaw)
          self._ax.arrow(tool_target_pos.x, tool_target_pos.y, dx, dy, head_width=15, head_length=15, fc='gray', ec='gray', alpha=0.5)

      self._ax.set(title=title, xlabel="X (mm)", ylabel="Y (mm)", xlim=(-self._max_reach, self._max_reach), ylim=(-self._max_reach, self._max_reach))
      self._ax.set_aspect('equal', adjustable='box')
      self._ax.grid(True)
      self._ax.legend()
      plt.pause(0.01)

  def _update_velocity_plot(self, total_duration: float):
      """Updates the velocity plot in real-time."""
      if not self.history:
          return

      # Initialize the velocity plot if it doesn't exist
      if self._vel_fig is None or not plt.fignum_exists(self._vel_fig.number):
          # Create a new figure for velocities
          self._vel_fig, self._vel_axs = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
          self._vel_fig.suptitle('Real-time Velocity Profiles', fontsize=16)
          plt.ion() # Turn on interactive mode
          plt.show()

      # Extract data from history
      times = [h['t'] for h in self.history]
      vj2 = [np.rad2deg(h['vj2']) for h in self.history]
      vj3 = [np.rad2deg(h['vj3']) for h in self.history]
      vj4 = [np.rad2deg(h['vj4']) for h in self.history]
      v_cart = [h['v_cart'] for h in self.history]

      # Clear previous plots on both axes
      self._vel_axs[0].clear()
      self._vel_axs[1].clear()

      # Plot Joint Velocities
      self._vel_axs[0].plot(times, vj2, label='Joint 2 Velocity')
      self._vel_axs[0].plot(times, vj3, label='Joint 3 Velocity')
      self._vel_axs[0].plot(times, vj4, label='Joint 4 Velocity')
      self._vel_axs[0].set_ylabel('Joint Velocity (deg/s)')
      self._vel_axs[0].grid(True)
      self._vel_axs[0].legend()
      self._vel_axs[0].set_xlim(0, total_duration) # Set fixed x-axis limit

      # Plot Cartesian Velocity
      self._vel_axs[1].plot(times, v_cart, label='Cartesian TCP Speed', color='r')
      self._vel_axs[1].set_xlabel('Time (s)')
      self._vel_axs[1].set_ylabel('TCP Speed (mm/s)')
      self._vel_axs[1].grid(True)
      self._vel_axs[1].legend()
      self._vel_axs[1].set_xlim(0, total_duration) # Set fixed x-axis limit
      
      plt.pause(0.001) # Allow the plot to refresh

  def plot_velocity_history(self):
      """Plots the velocity of each joint and the Cartesian tool speed from the last move."""
      if not self.history:
          print("No history to plot.")
          return

      # Extract data from history
      times = [h['t'] for h in self.history]
      vj2 = [np.rad2deg(h['vj2']) for h in self.history]
      vj3 = [np.rad2deg(h['vj3']) for h in self.history]
      vj4 = [np.rad2deg(h['vj4']) for h in self.history]
      v_cart = [h['v_cart'] for h in self.history]

      fig, axs = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
      fig.suptitle('Velocity Profiles of Last Move', fontsize=16)

      # Plot Joint Velocities
      axs[0].plot(times, vj2, label='Joint 2 Velocity')
      axs[0].plot(times, vj3, label='Joint 3 Velocity')
      axs[0].plot(times, vj4, label='Joint 4 Velocity')
      axs[0].set_ylabel('Joint Velocity (deg/s)')
      axs[0].grid(True)
      axs[0].legend()

      # Plot Cartesian Velocity
      axs[1].plot(times, v_cart, label='Cartesian TCP Speed', color='r')
      axs[1].set_xlabel('Time (s)')
      axs[1].set_ylabel('TCP Speed (mm/s)')
      axs[1].grid(True)
      axs[1].legend()

      plt.show()