"""Stage definition and class code."""

import numpy as np

from . import meshes
from .inertial import map_inertia_tensor


class Rocket():
    """Yep, it's a rocket."""

    def __init__(self, cfg:dict):
        
        stages = cfg['stages']

        self.stages = {}

        for k, s in stages.items():



    def add_stage(self, stg:dict):
        """Adds a stage to the stage tree.
        
        The stage is added to a named dict, self.stages.

        Its level is added to the tree, self.stage_tree

        We also need a staging sequence. This is some sequence that
        ensures that stages are dropped in the right order. How do
        I assign a stage? Name seems a good idea. List of names?

        Otherwise, we can store a list of lists?
        """

        pass






class Stage():
    """Stages are the largest building blocks of rockets.

    A rocket contains at least one stage, and can drop them in any order
    permitted by its staging tree. When a stage is dropped, it becomes its
    own rocket, and is simulated till it hits the ground.
    
    A stage contains both primitive meshes which are combined into its static
    mesh, and Modules, which have state and are themselves composed of primitive
    meshes."""

    def __init__(self, **kwargs):

        self.static_meshes = {}
        self.static_mass, self.static_com, self.static_moi = 0.0, np.zeros(3), np.zeros((3, 3))
        for k, m in kwargs.get('static_meshes').items(): # FIXME: what if None?

            # create the mesh
            mesher = getattr(meshes, m['name'], None)
            mesh = mesher(m['args'])
            mesh.rotate(m['root'][:4], origin=np.zeros(3))
            mesh.translate(m['root'][4:])

            self.static_meshes.update({k:mesh})
            mass, com, moi = mesh.get_mass_properties_with_density(m['density'])
            self.static_com = (self.static_mass*self.static_com + mass*com) / (self.static_mass + mass)
            self.static_mass += mass

            # rotating mesh rotates the MoI tensor, but still calculated about CoM.
            # therefore, we must simply apply parallel axis with a change of reference
            # TODO: accept no input for origin, to assume it does not move
            self.static_moi += map_inertia_tensor(moi, mass,com=com, origin=np.zeros(3))

        self.static_moi = map_inertia_tensor(moi=self.static_moi,
                                             m=self.static_mass,
                                             com=self.static_com,
                                             origin=self.static_com,
                                             ref=np.zeros(3))

        # TODO: initialise modules
        self.mass, self.com, self.moi = 0.0, np.zeros(3), np.zeros((3,3))
        for k, mdl in kwargs.get('modules').items():
            pass

        # add module properties to static properties for totals
