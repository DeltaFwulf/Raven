"""Utility functions for 3D vectors."""

from math import pi, cos, sin, atan2, copysign, acos
import numpy as np
from numpy.linalg import norm
import numba


def cartesian2coords(x:np.ndarray) -> np.ndarray:
    """Returns ENU coordinates given a cartesian vector.
    
    input: [x, y, z] cartesian vector

    - prime meridian lies on the xz plane, +x direction
    - north pole parallel with +z

    returns: [east(rad), north(rad), up(m)]
    """

    r = norm(x)
    if r == 0:
        return np.zeros(3)

    lat = 0.5*pi - acos(x[2] / r)
    lon = (copysign(1.0, x[1])*acos(x[0] / norm(x[:2]))) % (2*pi)

    return np.r_[lon, lat, r]


def coords2cartesian(lat:float, lon:float, r:float) -> np.ndarray:
    """Returns a cartesian vector given latitude, longitude, and radius"""

    if r < 0 or abs(lat) > pi or not 0 <= lon <= 2*pi:
        raise ValueError

    return r*np.r_[cos(lat)*cos(lon), cos(lat)*sin(lon), sin(lat)]


def angle_signed(a:np.ndarray, b:np.ndarray, normal:np.ndarray) -> float:
    """Gets the angle from vecA to vecB in the correct direction, given that they both lie on a known plane."""

    if norm(a) == 0 or norm(b) == 0 or norm(normal) == 0:
        raise ValueError

    a /= norm(a)
    b /= norm(b)
    normal /= norm(normal)

    if norm((a + b)*normal) > 1e-12: # vectors must be coplanar and no vector may have zero-length
        raise ValueError

    return atan2(np.dot(np.cross(a, b), normal), np.dot(a, b))


def project_vector(a:np.ndarray, b:np.ndarray, normal:bool) -> np.ndarray:
    """Projects vector A along vector B, returns either 'parallel' or 'normal' component of vector A to vector B."""
    parallel = np.dot(a, b)*b / norm(b)**2

    return (a - parallel) if normal else parallel


def rotate_quaternion(vec:np.ndarray, q:np.ndarray) -> np.ndarray:
    """Rotates a vector given a unit quaternion.
    
    Source of equation: 
    https://en.wikipedia.org/wiki/Conversion_between_quaternions_and_Euler_angles"""

    t = cross(2*q[1:], vec)
    return vec + q[0]*t + cross(q[1:], t)


def hamilton(qa:np.ndarray, qb:np.ndarray) -> np.ndarray:
    """Multiply two quaternions together, aka the Hamilton Product."""
    return np.r_[qa[0]*qb[0] - np.dot(qa[1:],qb[1:]), qa[0]*qb[1:] + qa[1:]*qb[0] + cross(qa[1:], qb[1:])]


def nhamilton(qa:np.ndarray, qb:np.ndarray) -> np.ndarray:
    """Chains two sets of quaternions together, qb qa, to obtain a combined rotation."""

    q_out = np.zeros((qa.shape[0], 4))
    q_out[:, 0] = qa[:, 0]*qb[:, 0] - np.sum(qa[:, 1:]*qb[:, 1:], axis=1)
    q_out[:, 1:] = (qa[:, 0]*qb[:, 1:].T + qb[:, 0]*qa[:, 1:].T).T + np.cross(qa[:, 1:], qb[:, 1:], axis=1)
    return q_out


def transform(vec:np.ndarray, q:np.ndarray=np.array([1, 0, 0, 0]), origin:np.ndarray=np.zeros(3), invert:bool=False) -> np.ndarray:
    """Rotates vec about (0,0,0) with attitude quaternion q, then translates by 'origin'.
    
    If invert is True, the transformation is inverted."""

    if invert:
        vec = vec - origin
        t = cross(-2*q[1:], vec)
        return vec + q[0]*t + cross(-q[1:], t)

    t = cross(2*q[1:], vec)
    return vec + q[0]*t + cross(q[1:], t) + origin


def ntransform(vecs:np.ndarray, q:np.ndarray=np.array([[1, 0, 0, 0]]), origin:np.ndarray=np.zeros((1, 3)), invert:bool=False) -> np.ndarray:
    """Applies frame transformation, row-wise to a set of vectors.

    Given a vector in some reference frame, and that frame's rotation and origin within
    its parent, returns the vector within the parent frame.

    By setting 'invert' to True, performs the opposite function: given a vector within
    the parent frame, maps this same vector into the reference frame with given orientation
    and origin."""

    if np.ndim(vecs) == 1:
        vecs = vecs.reshape(-1, 3)

    if np.ndim(q) == 1:
        q = q.reshape(-1, 4)

    if np.ndim(origin) == 1:
        origin = origin.reshape(-1, 3)

    if invert:
        vecs = vecs - origin
        t = np.cross(2*-q[:, 1:], vecs, axis=1)
        return vecs + q[:, 0].reshape(-1, 1)*t + np.cross(-q[:, 1:], t, axis=1)

    t = np.cross(2*q[:, 1:], vecs, axis=1)
    return vecs + q[:, 0].reshape(-1, 1)*t + np.cross(q[:, 1:], t, axis=1) + origin


def rotate_axis_angle(vec:np.ndarray, axis:np.ndarray, ang:float) -> np.ndarray:
    """Rotates the input vector by ang about the axis of rotation."""

    q = np.r_[cos(ang / 2), axis*sin(ang / 2) / norm(axis)]
    return rotate_quaternion(vec, q)


@numba.jit(nopython=True)
def cross(a:np.ndarray, b:np.ndarray) -> np.ndarray:
    """Pure python cross product, with lower overhead than np.cross, maybe?"""

    i = a[1]*b[2] - a[2]*b[1]
    j = a[2]*b[0] - a[0]*b[2]
    k = a[0]*b[1] - a[1]*b[0]

    return np.array([i, j, k])


@numba.jit(nopython=True)
def quaternion2rotation_matrix(q:np.ndarray) -> np.ndarray:
    """Returns a 3x3 rotation matrix from an attitude quaternion."""

    r = np.zeros((3, 3), float)
    r[0, 0] = 1 - 2*(q[2]**2 + q[3]**2)
    r[0, 1] = 2*(q[1]*q[2] - q[3]*q[0])
    r[0, 2] = 2*(q[1]*q[3] + q[2]*q[0])
    r[1, 0] = 2*(q[1]*q[2] + q[3]*q[0])
    r[1, 1] = 1 - 2*(q[1]**2 + q[3]**2)
    r[1, 2] = 2*(q[2]*q[3] - q[1]*q[0])
    r[2, 0] = 2*(q[1]*q[3] - q[2]*q[0])
    r[2, 1] = 2*(q[2]*q[3] + q[1]*q[0])
    r[2, 2] = 1 - 2*(q[1]**2 + q[2]**2)

    return r


def relative_quaternion(a:np.ndarray, b:np.ndarray) -> np.ndarray:
    """Calculates the attitude quaternion that rotates a to b.

    a and b are assumed to have equal magnitude."""

    a /= norm(a)
    b /= norm(b)

    ang = np.arccos(np.dot(a, b))
    axis = cross(a, b)

    return np.r_[np.cos(ang / 2), np.sin(ang / 2)*axis]


def quaternion2axis_angle(q:np.ndarray) -> tuple[np.ndarray, float]:
    """Given an attitude quaternion, returns the equivalent rotation axis and angle."""

    ang = 2*np.acos(q[0])
    axis = np.array(q[1:]) if norm(q[1:]) > 0.0 else np.array([1, 0, 0])

    return axis / np.linalg.norm(axis), ang
