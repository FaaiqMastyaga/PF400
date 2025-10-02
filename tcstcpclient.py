from dataclasses import dataclass
from State import *

import socket

# TCS_Users_Guide_3.0C1.doc

@dataclass
class Profile:
	speed: float
	speed2: float
	accel: float
	decel: float
	acc_ramp: float
	dec_ramp: float
	in_range: float
	straight: bool

	@staticmethod
	def from_list(val):
		return Profile(
			speed = float(val[0]),
			speed2 = float(val[1]),
			accel = float(val[2]),
			decel = float(val[3]),
			acc_ramp = float(val[4]),
			dec_ramp = float(val[5]),
			in_range = float(val[6]),
			straight = int(val[7]) != 0)

	def __str__(self):
		straight = 1 if self.straight else 0
		return '%.1f %.1f %.1f %.1f %.2f %.2f %.1f %d' % (
			self.speed, self.speed2, self.accel, self.decel, self.acc_ramp, self.dec_ramp, self.in_range, straight)

class TcsTcpClient:
	def __init__(self, ip, port=10100):
		self._s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
		self._default_timeout = 10
		self._s.settimeout(self._default_timeout)
		self._f = self._s.makefile()
		self._tcp_ip = ip
		self._tcp_port = port
	
	def send_and_receive(self, s:str):
		# TODO: Flush receive buffer before receiving
		self._s.send((s + '\r\n').encode())
		ret = self._f.readline().strip()
		ret_tokens = ret.split(' ')
		replycode = int(ret_tokens[0])
		if replycode != 0:
			raise RuntimeError(ret)
		return ret_tokens[1:]
	
	def open(self):
		self._s.connect((self._tcp_ip, self._tcp_port))
		
		# Check for sticky errors in the controller
		# This will result in exception if there's an error
		self.nop()
	
	def close(self):
		self._s.close()

	def get_version_string(self) -> str:
		return ' '.join(self.send_and_receive('version'))
	
	def is_high_power(self) -> bool:
		ret = self.send_and_receive('hp')
		return int(ret[0]) != 0

	def set_high_power(self, on):
		if on == True:
			self._s.settimeout(10)
			try:
				ret = self.send_and_receive('hp 1 10')
			finally:
				self._s.settimeout(self._default_timeout)
			return ret
		else:
			return self.send_and_receive('hp 0')
		
	def get_system_speed(self) -> int:
		return int(self.send_and_receive('mspeed')[0])
	
	def set_system_speed(self, value:int):
		return self.send_and_receive('mspeed %d' % value)
		
	def get_joint_pos(self):
		ret = self.send_and_receive('wherej')
		return JointPos.from_list(ret)
	
	def move_joint(self, joint_pos:JointPos, profile_index:int=1):
		cmd_string = 'movej %d %s' % (profile_index, joint_pos)
		return self.send_and_receive(cmd_string)
	
	def get_cartesian_pos(self):
		ret = self.send_and_receive('wherec')
		return CartesianPos.from_list(ret)

	def get_cartesian_pos_ts(self):
		ret = self.send_and_receive('wherects')
		print(ret)
		# return CartesianPos.from_list(ret)
	
	def move_cartesian(self, cartesian_pos:CartesianPos, profile_index:int=1):
		cmd_string = 'movec %d %s' % (profile_index, cartesian_pos)
		return self.send_and_receive(cmd_string)
	
	def move_one_axis(self, joint_idx:int, pos:float, profile_index:int=1):
		cmd_string = 'moveoneaxis %d %f %d' % (joint_idx, pos, profile_index)
		return self.send_and_receive(cmd_string)
	
	def move_cartesian_partial(self, **kwargs):
		cartesian_pos = self.get_cartesian_pos()
		try:
			cartesian_pos.x = kwargs['x']
		except KeyError:
			pass

		try:
			cartesian_pos.y = kwargs['y']
		except KeyError:
			pass

		try:
			cartesian_pos.z = kwargs['z']
		except KeyError:
			pass

		try:
			cartesian_pos.yaw = kwargs['yaw']
		except KeyError:
			pass

		try:
			cartesian_pos.pitch = kwargs['pitch']
		except KeyError:
			pass

		try:
			cartesian_pos.roll = kwargs['roll']
		except KeyError:
			pass

		return self.move_cartesian(cartesian_pos)

	def move_cartesian_rel(self, **kwargs):
		cartesian_pos = self.get_cartesian_pos()
		cartesian_pos.x += kwargs.get('dx', 0)
		cartesian_pos.y += kwargs.get('dy', 0)
		cartesian_pos.z += kwargs.get('dz', 0)
		cartesian_pos.yaw += kwargs.get('dyaw', 0)
		cartesian_pos.pitch += kwargs.get('dpitch', 0)
		cartesian_pos.roll += kwargs.get('droll', 0)

		return self.move_cartesian(cartesian_pos)
	
	# def start_velocity_mode(self):
	# 	return self.send_and_receive('velmode 1')
		
	# def stop_velocity_mode(self):
	# 	return self.send_and_receive('velmode 0')
		
	# def set_velocity(self, j1, j2, j3, j4):
	# 	cmd_string = 'setvel %f %f %f %f' % (j1, j2, j3, j4)
	# 	return self.send_and_receive(cmd_string)
	
	def is_attached(self):
		ret = self.send_and_receive('attach')
		return int(ret[0]) != 0

	def attach(self, on:bool):
		if (on == True):
			self.send_and_receive('attach 1')
		else:
			self.send_and_receive('attach 0')
	
	def home(self):
		self._s.settimeout(60)
		try:
			ret = self.send_and_receive('home')
		finally:
			self._s.settimeout(self._default_timeout)
		return ret
	
	def get_profile(self, profile_index:int):
		ret = self.send_and_receive('profile %d' % profile_index)
		if int(ret[0]) != profile_index:
			raise RuntimeError("Returned profile_index does not match %d" % int(ret[0]))
		return Profile.from_list(ret[1:])
	
	def set_profile(self, profile_index:int, profile:Profile):
		return self.send_and_receive('profile %d %s' % (profile_index, profile))

	def wait_move_done(self, timeout:float=10):
		self._s.settimeout(timeout)
		try:
			ret = self.send_and_receive('waitforeom')
		finally:
			self._s.settimeout(self._default_timeout)
		return ret
	
	def stop(self):
		return self.send_and_receive('halt')
	
	def nop(self):
		return self.send_and_receive('nop')
	
	def get_tool_dimensions(self):
		ret = self.send_and_receive('tool')
		return CartesianPos.from_list(ret)

	def set_tool_dimensions(self, cartesian_pos:CartesianPos):
		cmd_string = 'tool %s' % cartesian_pos
		return self.send_and_receive(cmd_string)
	
	def set_vel_mode(self, on: bool, profile: int=1):
		if on:
			return self.send_and_receive(f'velmode 1 {profile}')
		else:
			return self.send_and_receive('velmode 0')
		
	def set_joint_vel(self, joint_vel: JointVel, profile: int=1):
		cmd_string = f'setvel {profile} {joint_vel}'
		_ = self.send_and_receive(cmd_string)