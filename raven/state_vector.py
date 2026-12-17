"""The state vector handles all simulation dynamics information."""

from collections import namedtuple
from dataclasses import dataclass
import numpy as np

from .vectors import ntransform

@dataclass
class State:
    """Stores all index ranges for the state vector."""

    length = 42
    X = np.array([0, 1, 2])
    V = np.array([3, 4, 5])
    Q = np.array([6, 7, 8, 9])
    W = np.array([10, 11, 12])
    M = 13
    MDOT = 14
    COM = np.array([15, 16, 17])
    I = np.array([18, 19, 20, 21, 22, 23, 24, 25, 26])
    IDOT = np.array([27, 28, 29, 30, 31, 32, 33, 34, 35])
    F = np.array([36, 37, 38])
    T = np.array([39, 40, 41])


    @staticmethod
    def split(state_vec:np.ndarray) -> namedtuple:
        """Splits a state vector into a dictionary with correct keys."""

        if np.ndim(state_vec) == 1:
            state_vec.reshape((1, -1))

        com_bu = ntransform(state_vec[:, State.COM], state_vec[:, State.Q])
        v_rot = ntransform(np.cross(state_vec[:, State.W], state_vec[:, State.COM], axis=1),
                           q=state_vec[:, State.Q])

        SplitState = namedtuple("State", ['x',
                                          'x_root',
                                          'v',
                                          'v_root',
                                          'q',
                                          'omega',
                                          'm',
                                          'mdot',
                                          'com',
                                          'moi',
                                          'moi_dot',
                                          'force',
                                          'torque'])

        return SplitState(state_vec[:, State.X],
                          state_vec[:, State.X] - com_bu,
                          state_vec[:, State.V],
                          state_vec[:, State.V] + v_rot,
                          state_vec[:, State.Q],
                          state_vec[:, State.W],
                          state_vec[:, State.M],
                          state_vec[:, State.MDOT],
                          state_vec[:, State.COM],
                          state_vec[:, State.I],
                          state_vec[:, State.IDOT],
                          state_vec[:, State.F],
                          state_vec[:, State.T])
