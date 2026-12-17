"""Solvers for system state vectors."""

from copy import copy
import numpy as np
from numpy.linalg import inv, norm

from .state_vector import State
from .vectors import transform, ntransform, nhamilton, cross


def diff_state(x:np.ndarray, props:list[dict]) -> np.ndarray:
    """Differentiates the state vector."""

    dx = np.zeros_like(x)
    force = ntransform(vecs=x[:, State.F], q=x[:, State.Q])
    torque = x[:, State.T] # add aerodynamic torques to this
    dx[:, State.M] = x[:, State.MDOT]
    dx[:, State.X] = x[:, State.V]
    dx[:, State.Q] = 0.5*nhamilton(x[:, State.Q],
                                   np.hstack((np.zeros((x.shape[0], 1)),
                                   x[:, State.W])))

    # Coupled perturbations
    for i, a in enumerate(x):
        for j, b in enumerate(x):
            if i == j or props[j]['type'] != 0:
                continue

            # gravity
            s = a[State.X] - b[State.X]
            s_mag = norm(s)
            dx[i, State.V] -= 6.67408e-11*b[State.M]*s / s_mag**3

            # aerodynamics
            if props[i]['type'] != 0 and props[j]['type'] == 0 and props[j]['atmosphere'] is not None:
                air = props[j]['atmosphere'](s_mag - props[j]['r'])
                v_rel = b[State.V] + cross(transform(vec=b[State.W], q=b[State.Q]), s) - a[State.V]
                force[i] += 0.5*air[2]*v_rel*norm(v_rel)*props[i]['cda']

                # TODO: add aerodynamic torques
                # torque[i] += 0.0

        moi_a = a[State.I].reshape((3, 3))
        dx[i, State.W] += inv(moi_a) @ (torque[i] - cross(a[State.W], moi_a @ a[State.W]))

    dx[:, State.V] += (force.T / x[:, State.M]).T

    return dx


def rk45(x0:np.ndarray, props:list[dict], h_in:float, atol:float, rtol:float, hmax:float) -> tuple[np.ndarray, float, float]:
    """RK4 solver with adaptive timestep control."""

    delta = 2
    h_new = copy(h_in)

    while delta > 1:
        h = h_new
        # compute internal stages
        k1 = diff_state(x0, props)
        k2 = diff_state(x0 + 0.25*h*k1, props)
        k3 = diff_state(x0 + h*(3*k1 / 32 + 9*k2 / 32), props)
        k4 = diff_state(x0 + (h / 2197)*(1932*k1 - 7200*k2 + 7296*k3), props)
        k5 = diff_state(x0 + h*(439*k1 / 216 - 8*k2 + 3680*k3 / 513 - 845*k4 / 4104), props)
        k6 = diff_state(x0 + h*(-8*k1 / 27 + 2*k2 - 3544*k3 / 2565 + 1859*k4 / 4104 - 11*k5 / 40), props)

        # compute 4th and 5th order estimates
        x4 = h*((25 / 216)*k1 + (1408 / 2565)*k3 + (2197/4104)*k4 - 0.2*k5)
        x5 = h*((16 / 135)*k1 + (6656 / 12825)*k3 + (28561 / 56430)*k4 - (9 / 50)*k5 + (2 / 55)*k6)

        # calculate tolerance and delta
        tol = atol + rtol*max(np.max(x4), np.max(x5))
        delta = np.linalg.norm((x5 - x4) / (tol*x0.size))
        h_new = min(hmax, h*min(5, delta**(-0.2)))

    return x0 + x5, h, h_new
