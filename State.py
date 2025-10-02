import numpy as np
from dataclasses import dataclass

@dataclass
class CartesianState:
	x: float = 0.0
	y: float = 0.0
	z: float = 0.0
	yaw: float = 0.0
	pitch: float = 0.0
	roll: float = 0.0

	@staticmethod
	def from_list(val):
		return CartesianState(
			x = float(val[0]),
			y = float(val[1]),
			z = float(val[2]),
			yaw = float(val[3]),
			pitch = float(val[4]),
			roll = float(val[5]))

	def __str__(self):
		return '%.3f %.3f %.3f %.3f %.3f %.3f' % (
			self.x, self.y, self.z, self.yaw, self.pitch, self.roll)

	def __add__(self, other):
		return CartesianState(
			x = self.x + other.x,
			y = self.y + other.y,
			z = self.z + other.z,
			yaw = self.yaw + other.yaw,
			pitch = self.pitch + other.pitch,
			roll = self.roll + other.roll,
		)

	def __sub__(self, other):
		return CartesianState(
			x = self.x - other.x,
			y = self.y - other.y,
			z = self.z - other.z,
			yaw = self.yaw - other.yaw,
			pitch = self.pitch - other.pitch,
			roll = self.roll - other.roll,
		)
	
	def __mul__(self, scalar):
		return CartesianState(
			x = self.x * scalar,
			y = self.y * scalar,
			z = self.z * scalar,
			yaw = self.yaw * scalar,
			pitch = self.pitch * scalar,
			roll = self.roll * scalar,
		)
	__rmul__ = __mul__

	def __pow__(self, scalar):
		return CartesianState(
			x = self.x ** scalar,
			y = self.y ** scalar,
			z = self.z ** scalar,
			yaw = self.yaw ** scalar,
			pitch = self.pitch ** scalar,
			roll = self.roll ** scalar,
		)

	def to_rad(self):
		"""Returns a new CartesianState object with angle values converted to radians."""
		return CartesianState(
			x = self.x,
			y = self.y,
			z = self.z,
			yaw = np.deg2rad(self.yaw),
			pitch = np.deg2rad(self.pitch),
			roll = np.deg2rad(self.roll),
		)

	def to_deg(self):
		"""Returns a new CartesianState object with angle values converted to degrees."""
		return CartesianState(
			x = self.x,
			y = self.y,
			z = self.z,
			yaw = np.rad2deg(self.yaw),
			pitch = np.rad2deg(self.pitch),
			roll = np.rad2deg(self.roll),
		)

@dataclass
class JointState:
	j1: float = 0.0
	j2: float = 0.0
	j3: float = 0.0
	j4: float = 0.0
	j5: float = 0.0

	@staticmethod
	def from_list(val):
		return JointState(
			j1 = float(val[0]),
			j2 = float(val[1]),
			j3 = float(val[2]),
			j4 = float(val[3]),
			j5 = float(val[4]))

	def __str__(self):
		return '%.3f %.3f %.3f %.3f %.3f' % (
			self.j1, self.j2, self.j3, self.j4, self.j5)

	def __add__(self, other):
		return JointState(
			j1 = self.j1 + other.j1,
			j2 = self.j2 + other.j2,
			j3 = self.j3 + other.j3,
			j4 = self.j4 + other.j4,
			j5 = self.j5 + other.j5,
		)

	def __sub__(self, other):
		return JointState(
			j1 = self.j1 - other.j1,
			j2 = self.j2 - other.j2,
			j3 = self.j3 - other.j3,
			j4 = self.j4 - other.j4,
			j5 = self.j5 - other.j5,
		)
	
	def __mul__(self, scalar):
		return JointState(
			j1 = self.j1 * scalar,
			j2 = self.j2 * scalar,
			j3 = self.j3 * scalar,
			j4 = self.j4 * scalar,
			j5 = self.j5 * scalar,
		)
	__rmul__ = __mul__

	def __pow__(self, scalar):
		return JointState(
			j1 = self.j1 ** scalar,
			j2 = self.j2 ** scalar,
			j3 = self.j3 ** scalar,
			j4 = self.j4 ** scalar,
			j5 = self.j5 ** scalar,
		)

	def to_rad(self):
		"""Returns a new JointState object with all values converted to radians."""
		return JointState(
			j1 = self.j1,
			j2 = np.deg2rad(self.j2),
			j3 = np.deg2rad(self.j3),
			j4 = np.deg2rad(self.j4),
			j5 = self.j5,
		)

	def to_deg(self):
		"""Returns a new JointState object with all values converted to degrees."""
		return JointState(
			j1 = self.j1,
			j2 = np.rad2deg(self.j2),
			j3 = np.rad2deg(self.j3),
			j4 = np.rad2deg(self.j4),
			j5 = self.j5,
		)

# Aliases for clarity
CartesianPos = CartesianState
CartesianVel = CartesianState
JointPos = JointState
JointVel = JointState