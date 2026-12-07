"""Stage definition and class code."""

import numpy as np

from . import meshes
from .inertial import map_inertia_tensor, ntransform


# XXX: would storing as a dict actually be better, then have rocket-specific functions?

class Rocket():
    """Yep, it's a rocket."""

    def __init__(self, cfg:dict):

        self.mass, self.com, self.moi = 0.0, np.zeros(3), np.zeros((3,3))
        self.force, self.torque, self.mdot = np.zeros(3), np.zeros(3), np.zeros(3)
        self.stage_seq = cfg['sequence'] # staging order
        # TODO: give list of stage activations

        self.stages = {}
        # TODO: identify and add the root stage (can only be one)
        for s in cfg['stages'].values():
            if s['parent'] not in self.stages: # wait till parent exists
                continue

            self.add_stage(self.stages[s['parent']], s)

        self.update_inertial()
        self.update_state(cfg['state'])
        self.update_perts() # TODO: figure out what modules might need (active stage, throttle, etc).


    def add_stage(self, parent:dict, stg_cfg:dict):
        """Adds a stage to the tree, under its parent."""

        stage = {'root':stg_cfg['root'],
                 'static_meshes':{},
                 'static_mass':0.0,
                 'static_com':np.zeros(3),
                 'static_moi':np.zeros((3,3)),
                 'children':{}}

        for k, m in stg_cfg.get('static_meshes'):

            # create the mesh
            mesher = getattr(meshes, m['name'], None)
            mesh = mesher(m['args'])
            mesh.rotate(m['root'][:4], origin=np.zeros(3))
            mesh.translate(m['root'][4:])

            stage['static_meshes'].update({k:mesh})
            mass, com, moi = mesh.get_mass_properties_with_density(m['density'])
            stage['static_com'] = (stage['static_mass']*stage['static_com'] + mass*com) / (stage['static_mass'] + mass)
            stage['static_mass'] += mass

            # rotating mesh rotates the MoI tensor, but still calculated about CoM.
            # therefore, we must simply apply parallel axis with a change of reference
            stage['static_moi'] += map_inertia_tensor(moi, mass,com=com, origin=np.zeros(3))

        stage['static_moi'] = map_inertia_tensor(moi=stage['static_moi'],
                                                 m=stage['static_mass'],
                                                 com=stage['static_com'],
                                                 origin=stage['static_com'],
                                                 ref=np.zeros(3))

        # add under parent
        parent['children'].update({stg_cfg['id']:stage})


    def update_inertial(self):
        """Calculate rocket's total inertial properties.
        
        - self.mass is the total mass of all matter in the vehicle
        - self.com is the centre of mass in the root frame
        - self.moi is the inertia tensor about the centre of mass, axes parallel to root."""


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
                x_s = ntransform(x_c, q_c, o_c)
                i_s = map_inertia_tensor(i_c, m_c, x_s, np.zeros(3), q_c)

                com = (mass*com + m_c*x_s) / (mass + m_c)
                mass += m_c
                moi += i_s

            return mass, com, moi


        self.mass, self.com, moi_root = stage_props(s=self.stages.values()[0])
        self.moi = map_inertia_tensor(moi_root, self.mass, self.com, self.com, ref=np.zeros(3))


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


        loads, self.mdot = stage_perts(self.stages.values()[0])
        self.force = np.sum(loads[:, :3], axis=0)
        self.torque = np.sum(np.cross(loads[:, 3:], loads[:, :3], axis=0), axis=0)


    def update_state(self, state_vec:np.ndarray) -> None:
        """Update state fields from combined state vector."""

        self.x = np.vstack((self.x, state_vec[:3]))
        self.v = np.vstack((self.v, state_vec[3:6]))
        self.q = np.vstack((self.q, state_vec[6:10]))
        self.omega = np.vstack((self.omega, state_vec[10:13]))


    def get_state(self) -> np.ndarray:
        """Returns the rocket's current state vector."""

        return np.r_[self.x, self.v, self.q, self.omega, self.mass]


    def get_perts(self) -> np.ndarray:
        """Returns the rocket's current perturbations array."""

        return np.r_[self.force, self.torque, self.moi, self.mdot]
