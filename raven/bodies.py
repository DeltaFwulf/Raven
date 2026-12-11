"""Stage definition and class code."""

from dataclasses import dataclass
import numpy as np
import pyvista as pv

from . import meshes, atmosphere
from .inertial import map_inertia_tensor
from .vectors import transform, ntransform
from .state_vector import State


@dataclass
class Planet:
    """Represents a planetary body (large, with gravity, a radius, atmosphere)."""

    state:np.ndarray
    q_pci:np.ndarray
    r:float
    atmosphere:str
    colour:str

    def get_properties(self) -> dict:
        """Return planet-specific properties needed in rk45."""
        return {'type':0,
                'atmosphere':getattr(atmosphere, self.atmosphere, None),
                'r':self.r}


    def update_state(self, state_vec:np.ndarray) -> None:
        """Adds row to state vector."""

        self.state = np.vstack((self.state, state_vec))


    def split_state(self):
        """Splits state array into named fields, removes state array."""
        self.state = State.split(self.state)


    def get_mesh(self) -> pv.PolyData:
        """Return a polyvista mesh for a plotter to draw."""
        return pv.Sphere(radius=self.r)


class RigidBody:
    """An inert rigid body, defined by a number of meshes."""


    def __init__(self, state:np.ndarray, static_meshes:list, cda:float=0.0, **kwargs):
        self.state = state
        self.cda = cda
        self.meshes = []
        moi_root = np.zeros((3,3))
        self.state[State.COM] = np.zeros(3)
        for m in static_meshes:
            q = np.array(m['root'][0:4])
            o = np.array(m['root'][4:7])
            mesher = getattr(meshes, m['mesher'], None)
            mesh = mesher(**m['args'])
            mesh.move(q=q, translation=o)
            mass, com, moi = mesh.get_mass_properties_with_density(m['density'])[1:]
            self.state[State.COM] = (self.state[State.COM]*self.state[State.M] + com*mass) / (self.state[State.M] + mass)
            self.state[State.M] += mass
            moi_root += map_inertia_tensor(moi, mass, com, np.zeros(3))
            self.meshes.append(mesh)

        self.state[State.I] = map_inertia_tensor(moi=moi_root,
                                                 m=self.state[State.M],
                                                 com=self.state[State.COM],
                                                 origin=self.state[State.COM],
                                                 ref=np.zeros(3)).reshape(9)
        self.meshes = tuple(self.meshes)
        self.colour = 'grey' if kwargs.get('colour') is None else kwargs['colour']


    def get_properties(self) -> dict:
        """Return properties required by rk45()"""

        return {'type':1, 'cda':self.cda}


    def update_state(self, state_vec:np.ndarray) -> None:
        """Adds row to body state vector."""

        self.state = np.vstack((self.state, state_vec))

    def split_state(self):
        """Splits state array into named fields, removes state array."""
        self.state = State.split(self.state)


    def get_mesh(self) -> pv.PolyData:
        """Returns a pyvista shape ready to draw.
        
        Meshes are combined using the simple boolean union operator."""

        return pv.merge([pv.PolyData(m.pts, m.faces) for m in self.meshes])


class Rocket():
    """Yep, it's a rocket."""

    # FIXME: implement state vector com
    def __init__(self, state:np.ndarray, cfg:dict):

        self.com = np.zeros(3)
        self.stage_seq = cfg['sequence'] # staging order
        # TODO: give list of stage activations

        self.stages = {}

        # TODO: build frame tree recursively
        # FIXME: this will skip stages
        for s in cfg['stages'].values():
            if s['parent'] not in self.stages: # wait till parent exists
                continue

            self.add_stage(self.stages[s['parent']], s)

        self.state = state
        # TODO: update modules
        self.update()


    def get_properties(self) -> dict:
        """Return properties required by rk45"""
        return {}


    def add_stage(self, parent:dict, cfg:dict):
        """Adds a stage to the tree, under its parent."""

        stage = Stage(cfg['root'], cfg['static_meshes'], cfg['modules'])
        parent['children'].update({cfg['id']:stage})


    def update(self):
        """Referencing current configuration, updates fields in the state array."""

        # Inertial properties (m, com, moi)
        self.update_inertial()
        self.update_perts()


    def update_inertial(self):
        """Calculate rocket's total inertial properties.
        
        - mass is the total mass of all matter in the vehicle
        - self.com is the centre of mass in the root frame
        - moi is the inertia tensor about the centre of mass, axes parallel to root."""


        def stage_props(s:dict) -> tuple[float, np.ndarray, np.ndarray]:
            """Recursively sums a stage's properties and all it's children's properties.
            
            Returns the total (up to given stage) mass, CoM from stage's root, and
            MoI about root frame."""

            mass = s['mass']
            com = s['com']
            moi = map_inertia_tensor(s['moi'], s['mass'], s['com'], np.zeros(3)) # com to root

            # add childrens' properties (s)
            for c in s['children'].values():

                # c(c) + [cc](c)
                q_c, o_c = c['root'][:4], c['root'][4:]
                m_c, x_c, i_c = stage_props(c)

                # (c -> s)
                x_s = transform(x_c, q_c, o_c)
                i_s = map_inertia_tensor(i_c, m_c, x_s, np.zeros(3), q_c)

                com = (mass*com + m_c*x_s) / (mass + m_c)
                mass += m_c
                moi += i_s

            return mass, com, moi


        self.state[-1, State.M], self.com, moi_root = stage_props(s=self.stages.values()[0])
        self.state[-1, State.I] = map_inertia_tensor(moi_root,
                                                     self.state[State.M],
                                                     self.com,
                                                     self.com,
                                                     ref=np.zeros(3))


    def update_perts(self):
        """Returns a 2d array containing the total load and torque in each stage.
        
        Before calling this method, all modules should be up to date."""


        def stage_perts(s:dict) -> np.ndarray:
            """Return a 2D array of all loads and locations in stage s and its children.

            This array is expressed in s's root frame."""

            # obtain an array of all load vectors (s) and locations (s)
            loads, mdot = np.zeros((0, 6)), 0.0
            for mdl in s.get('modules'):
                # get_loads() should return the list in root frame
                loads = np.vstack((loads, mdl.get_loads()))
                mdot += mdl.mdot

            # obtain all childrens' loads (s) and locations (s)
            for c in s['children']:
                q_c, o_c = c['root'][:3], c['root'][3:]
                f_c, md_c = stage_perts(c)

                # (c -> s)
                f_c[:,:3] = ntransform(f_c[:, :3], q_c)
                f_c[:,3:] = ntransform(f_c[:, 3:], q_c, o_c)

                loads = np.vstack((loads, f_c))
                mdot += md_c

            return loads, mdot


        loads, self.state[-1, State.MDOT] = stage_perts(self.stages.values()[0])
        self.state[-1, State.F] = np.sum(loads[:, :3], axis=0)
        self.state[-1, State.T] = np.sum(np.cross(loads[:, 3:], loads[:, :3], axis=0), axis=0)


    def update_state(self, state_vec:np.ndarray) -> None:
        """Adds row to state vector."""

        self.state = np.vstack((self.state, state_vec))


    def split_state(self):
        """Splits state array into named fields, removes state array."""
        self.state = State.split(self.state)


class Stage:
    """A single stage within a rocket, composed of static meshes and modules."""


    def __init__(self, root:np.ndarray, static_meshes:list, modules:list):

        self.root = root
        self.static_mass, self.static_com, self.static_moi = 0.0, np.zeros(3), np.zeros((3,3))

        self.static_meshes = []
        for sm in static_meshes:
            mesher = getattr(meshes, sm['mesher'], None)
            q, o = np.array(sm['root'][:4]), np.array(sm['root'][4:7])
            mesh = mesher(sm['args'])
            mesh.move(q=q, translation=o)
            m, com, moi = mesh.get_mass_properties_with_density(sm['density'])[1:]
            self.static_com = (self.static_mass*self.static_com + m*com) / (self.static_mass + m)
            self.static_mass += m
            self.static_moi += map_inertia_tensor(moi, m, com=com, origin=np.zeros(3))
            self.static_meshes.append(mesh)

        self.static_meshes = tuple(self.static_meshes)

        # set up modules
        self.modules = [] # TODO: accept meshes


    def get_inertial(self) -> tuple[float, np.ndarray, np.ndarray]:
        """Return the total mass, centre of mass, moment of inertia of the stage.

        Returns properties relative to stage root frame."""

        mass, com, moi = 0.0, np.zeros(3), np.zeros((3, 3))
        for md in self.modules:
            # add properties
            com_r = transform(md.com, md.root[:4], md.root[4:7])
            com = (com*mass + com_r*md.mass) / (mass + md.mass)
            mass += md.mass
            moi += map_inertia_tensor(md.moi, md.mass, com_r, np.zeros(3), md.root[:4], ref=md.root[4:7])

        return mass, com, moi
