"""Check behaviour of variable moments of inertia."""

from copy import copy
import numpy as np

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from raven.plotter import animate
from raven.vectors import hamilton

def spin_cube() -> None:
    """Shrink a rotating cube down and see that it speeds up."""

    # Rotation should become stable

    runtime = {}
    runtime.update({'tf':100.0})
    runtime.update({'dt':0.05})
    runtime.update({'root_frame':'universal'})

    omega = np.array([0.1, 1, 0])
    q = np.array([1, 0, 0, 0])
    I = np.array([[416.667, 0, 0], [0, 833.333, 0], [0, 0, 1083.333]])
    Idot = np.array([[0, 0, 0], [0, 10, 0], [0, 0, 0]])

    # state: [q, omega, I, Idot], size = 24
    state = np.r_[q, omega, I.reshape(1, -1)[0], Idot.reshape(1, -1)[0]].reshape(1, -1)

    t = [0,]
    h = runtime['dt']

    while t[-1] < runtime['tf']:

        x_out, dt, h_new = rk45(state[-1, :], h_in=h, atol=1e-9, rtol=1e-9, hmax=0.05)
        t.append(t[-1] + dt)
        h = h_new
        state = np.vstack((state, x_out))

    cuboid = {}
    cuboid.update({'x':np.tile(np.zeros(3), (len(t), 1))})
    cuboid.update({'q':state[:, 0:4]})
    cuboid.update({'omega':state[:, 4:7]})
    cuboid.update({'I':state[:, 7:16]})
    cuboid.update({'properties':{'type':1}})
    bodies = {'cuboid':cuboid}

    runtime.update({'t':t})
    results = {'bodies':bodies, 'runtime':runtime}
    animate(results, freq=30, show_omega=True)


def diff_state(h:float, x:np.ndarray) -> np.ndarray:
    """Differentiates state vector."""

    dx = np.zeros_like(x)

    omega = x[4:7]
    I = x[7:16].reshape(3, 3)
    Idot = x[16:].reshape(3, 3)

    # calculate moment of inertia change
    dx[:4] = 0.5*hamilton(x[:4], np.r_[0, omega])
    dx[4:7] = -np.matmul(np.linalg.inv(I), np.matmul(Idot, omega) + np.cross(omega, np.matmul(I, omega)))
    dx[7:16] = x[16:]
    dx[16:] = np.zeros(9)

    return dx


def rk45(x0:np.ndarray, h_in:float, atol:float, rtol:float, hmax:float) -> tuple[np.ndarray, float, float]:
    """RK4 solver with adaptive timestep control."""

    delta = 2
    h_new = copy(h_in)

    while delta > 1:
        h = h_new
        # compute internal stages
        k1 = diff_state(0.0, x0)
        k2 = diff_state(h / 4, x0 + 0.25*h*k1)
        k3 = diff_state(3*h / 8, x0 + h*(3*k1 / 32 + 9*k2 / 32))
        k4 = diff_state(h*12 / 13, x0 + (h / 2197)*(1932*k1 - 7200*k2 + 7296*k3))
        k5 = diff_state(h, x0 + h*(439*k1 / 216 - 8*k2 + 3680*k3 / 513 - 845*k4 / 4104))
        k6 = diff_state(h / 2, x0 + h*(-8*k1 / 27 + 2*k2 - 3544*k3 / 2565 + 1859*k4 / 4104 - 11*k5 / 40))

        # compute 4th and 5th order estimates
        x4 = h*((25 / 216)*k1 + (1408 / 2565)*k3 + (2197/4104)*k4 - 0.2*k5)
        x5 = h*((16 / 135)*k1 + (6656 / 12825)*k3 + (28561 / 56430)*k4 - (9 / 50)*k5 + (2 / 55)*k6)

        # calculate tolerance and delta
        tol = atol + rtol*max(np.max(x4), np.max(x5))
        delta = np.linalg.norm((x5 - x4) / (tol*x0.size))
        r =min(5, delta**(-0.2))
        h_new = min(hmax, h*r)

    return x0 + x5, h, h_new



spin_cube()
