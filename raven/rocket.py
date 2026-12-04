"""Stage definition and class code."""

import numpy as np

from . import meshes
from .inertial import map_inertia_tensor
from .vectors import ntransform


class Rocket():
    """Yep, it's a rocket."""

    def __init__(self, cfg:dict):

        self.mass, self.com, self.moi = 0.0, np.zeros(3), np.zeros((3,3))
        self.stage_seq = cfg['sequence'] # staging order
        # TODO: give list of stage activations

        self.stages = {}
        # TODO: identify and add the root stage
        for s in cfg['stages'].values():
            if s['parent'] not in self.stages: # wait till parent exists
                continue

            self.add_stage(self.stages[s['parent']], s)

        self.update_inertial()
        self.state = np.zeros(14, float) # TODO: parse initial state (maybe outside though?)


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
            # TODO: accept no input for origin, to assume it does not move
            stage['static_moi'] += map_inertia_tensor(moi, mass,com=com, origin=np.zeros(3))

        stage['static_moi'] = map_inertia_tensor(moi=stage['static_moi'],
                                                 m=stage['static_mass'],
                                                 com=stage['static_com'],
                                                 origin=stage['static_com'],
                                                 ref=np.zeros(3))

        # add under parent
        parent['children'].update({stg_cfg['id']:stage})


    def update_inertial(self):
        """Get inertial properties from all stages, recursively."""

        def add_inertial(stage:dict) -> tuple[float, np.ndarray, np.ndarray]:
            """Adds inertial properties for all child stages in current root frame."""

            mass, com, moi = 0.0, np.zeros(3), np.zeros((3, 3))

            # XXX: not sure this logic is sound
            for c in stage['children'].values():

                if len(c['children']) > 0: # recurse if child has further children
                    m_c, x_c, i_c = add_inertial(c)
                    com = (mass*com + m_c*x_c) / (mass + m_c)
                    mass += m_c
                    moi += i_c

                else:
                    com = (mass*com + c['mass']*ntransform(c['com'], q=c['root'][:4], origin=c['root'][4:]))
                    mass += c['mass']
                    moi += map_inertia_tensor(c['moi'], c['mass'], com, np.zeros(3), q=c['root'][:4])

            # add current stage's properties
            com = (mass*com + stage['mass']*stage['com']) / (mass + stage['mass'])
            mass += stage['mass']
            moi = map_inertia_tensor(moi, mass, com, com, q=stage['root'][:4], ref=np.zeros(3))
            moi += stage['moi']

            return mass, com, moi

        root_stage = {}
        self.mass, self.com, self.moi = add_inertial(root_stage)
