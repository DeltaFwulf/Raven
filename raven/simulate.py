"""Orbit determination and simulation code."""

import numpy as np

from .bodies import Rocket
from .solvers import rk45
from .vectors import ntransform
from .state_vector import State

# FIXME: track position of bodies' com, rotate about this point, not root in plotters, etc.


def progress_bar(size:int, progress:float) -> str:
    """Draws a progress bar showing percentage complete with a filling bar."""
    p = round(progress*size)
    return f"{progress*100:03.1f}" + '% [' + '/'*p + (size - p)*'-' + ']'


def simulate(runtime:dict, bodies:dict) -> dict | None:
    """Simulate trajectory around a planet using RK4 solver."""

    state_len = State.length
    system_state = np.zeros((len(bodies), state_len))
    properties = []
    for n,b in enumerate(bodies.values()):
        system_state[n] = b.state
        properties.append(b.get_properties())

    h = runtime['dt']
    h_max = np.inf if not runtime.get('hmax') else runtime['hmax']
    t = [0.0,]

    system_state[:, State.X] = ntransform(system_state[:, State.COM],
                                          system_state[:, State.Q],
                                          system_state[:, State.X])

    while t[-1] < runtime['tf']:
        print(progress_bar(20, t[-1] / runtime['tf']) + f" (h = {h:0.1f} s)\t",end='\r', flush=True)

        

        system_state, h, h_new = rk45(system_state,
                                      properties,
                                      h,
                                      runtime['atol'],
                                      runtime['rtol'],
                                      min(h_max, runtime['tf'] - t[-1]))

        t.append(t[-1] + h)
        h = h_new

        if np.isnan(system_state).any():
            print("state contains NaN")
            return None

        for n, b in enumerate(bodies.values()):
            b.update_state(system_state[n])

            if isinstance(b, Rocket):
                b.update()
                system_state[n] = b.get_state() # with updated modules


    print("")
    for b in bodies.values():
        b.split_state()

    return {'runtime':runtime | {'t':t}, 'bodies':bodies}
