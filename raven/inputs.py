"""Functions for initialising simulation data."""

from os.path import join
from copy import copy
import numpy as np
from numpy.linalg import norm
import yaml

from .orbit import elements2state
from .vectors import coords2cartesian, cross, transform, ntransform, hamilton
from .bodies import Rocket, Planet, RigidBody
from .solvers import State


def parse_inputs(input_path:str) -> tuple[dict, dict] | None:
    """Parses an input file and initialises simulation bodies."""

    with open(input_path, 'r', encoding='utf-8') as f:
        data = yaml.load(f, Loader=yaml.SafeLoader)

    runtime = data.get('runtime')

    root_frame = runtime['root_frame'].split('/')
    if root_frame[0] != 'universal' and root_frame[0] not in data['bodies'].keys():
        print(f"Could not set {runtime['root_frame']} as root frame.")
        return None

    to_load = data.get('bodies') # should preserve order, as newer than python 3.7
    with open(join('raven', 'planets.yaml'), 'r', encoding='utf-8') as f:
        planets = yaml.load(f, Loader=yaml.SafeLoader)

    bodies = {}
    while len(to_load) > 0: # initialise a body, store in bodies, then delete its term in b_def
        loaded = []
        for k, b in to_load.items():

            parent = b.get('parent').split('/')
            if parent[0].lower() != 'universal' and parent[0].lower() not in to_load.keys():
                print(f"Body {k} is orphaned (no body named {parent[0]}).")
                return None

            # skip bodies whose parents have not yet been initialised
            if parent[0].lower() != 'universal' and bodies.get(parent[0]) is None:
                continue

            state = np.zeros(State.length)
            if parent[0].lower() == 'universal':
                state[:13] = np.array(b['rv'])

            else:
                p_body = bodies[parent[0]]
                if 'rv' in b and parent[1] == 'fixed':
                    state[:13] = state_from_rv(np.array(b['rv']), p_body.state)

                elif 'rv' in b and parent[1] == 'inertial':
                    state[:13] = state_from_rv(np.array(b['rv']), p_body.state, q_pci=p_body.q_pci)

                elif 'orbit' in b:
                    state[:13] = state_from_orbit(np.array(b['orbit']),
                                                           p_body.state[State.M],
                                                           p_body.state[State.X],
                                                           p_body.q_pci)

                elif 'coords' in b:
                    state[:13] = state_from_coords(np.array(b['coords']),
                                                p_body.r,
                                                p_body.state)

                else:
                    raise ValueError(f"Could not initialise {k} with parent {b['parent']}")

            if b['type'] == 0:
                pl = planets[b['planet']]
                state[State.M] = pl['m']
                state[State.I] = pl['I']
                body = Planet(state,
                              np.array(pl['q_pci']),
                              pl['r'],
                              pl['atmosphere'],
                              pl['colour'])
            elif b['type'] == 1:
                body = RigidBody(state, b['meshes'], colour=b.get('colour'))
            elif b['type'] == 2:
                body = Rocket(state, b) # TODO: define input arguments
            else:
                raise ValueError("Invalid body type value.")

            bodies.update({k:body})
            loaded.append(k)

        for l in loaded:
            to_load.pop(l)

    return runtime, bodies


def state_from_rv(vec:np.ndarray, state_p, **kwargs) -> np.ndarray:
    """Returns universal position vector from rv in parent frame."""

    # if parent is planet, and frame is fixed, use q_pci for rotation
    q = kwargs['q_pci'] if 'q_pci' in kwargs else state_p[6:10]
    pos = copy(vec)

    pos[State.X] = ntransform(vec[State.X], q=q, origin=state_p[State.X])
    v_rot = cross(state_p[State.W], pos[State.X]) if 'q_pci' in kwargs else np.zeros(3)
    pos[State.V] = ntransform(vec[State.V], q=q) + v_rot
    pos[State.Q] = hamilton(q, vec[State.Q])

    return pos


def state_from_orbit(vec:np.ndarray, mp:float, xp:np.ndarray, q_pci:np.ndarray) -> np.ndarray:
    """Returns standard position vector from orbital elements and orientation."""

    x, v = elements2state(vec[:6], 6.67408e-11*mp)
    xu = transform(x, q=q_pci, origin=xp)
    vu = transform(v, q=q_pci)
    qu = hamilton(q_pci, vec[6:10])

    return np.r_[xu, vu, qu, vec[10:13]]


def state_from_coords(coords:np.ndarray, r_p:float, state_p:np.ndarray) -> np.ndarray:
    """Given lat, lon, alt, v_neu, pitch, heading, roll, omega, get state_vec.
    
    - coords = [lat, lon, alt, v_neu, pitch, heading, roll, omega]
    - r_p = parent radius (must be planet)
    - state_p = parent body's state vector (universal frame)"""

    # this is in planet fixed frame
    x = coords2cartesian(np.deg2rad(coords[0]), np.deg2rad(coords[1]), r_p + coords[2])

    # basis vectors
    u = x / norm(x)
    e = cross(np.array([0, 0, 1]), u)
    n = cross(u, e)
    vf = coords[3]*n + coords[4]*e + coords[5]*u
    xu = ntransform(vecs=x, q=state_p[6:10], origin=state_p[0:3])
    vu = ntransform(vecs=vf, q=state_p[6:10]) +\
         cross(state_p[10:13], xu - state_p[0:3]) +\
         state_p[3:6]

    angs = np.deg2rad(0.5*coords[6:9])
    q_pitch = np.r_[np.cos(angs[0]), np.sin(angs[0])*np.array([0, 1, 0])]
    q_yaw = np.r_[np.cos(angs[1]), np.sin(angs[1])*np.array([0, 0, 1])]
    q_roll = np.r_[np.cos(angs[2]), np.sin(angs[2])*np.array([1, 0, 0])]
    qu = hamilton(q_pitch, hamilton(q_yaw, hamilton(q_roll, state_p[6:10])))

    return np.r_[xu, vu, qu, coords[10:13]]
