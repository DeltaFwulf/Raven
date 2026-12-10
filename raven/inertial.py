"""Code for manipulating inertial properties of rigid bodies."""

from copy import copy
import numpy as np

from .vectors import transform, ntransform


def map_inertia_tensor(moi:np.ndarray, m:float, com:np.ndarray, origin:np.ndarray, q:np.ndarray|None=None, **kwargs) -> np.ndarray:
    """Recalculates an objects moment of inertia tensor, I, in a new reference frame.

    Pass 'ref' keyword argument to define the centre of rotation when calculating moi,
    otherwise assumed to be the centre of mass.

    All input vectors are expressed within the object's root frame.
        
    Off-centroid effects are calculated via a generalised form
    of the parallel axis theorem: https://doi.org/10.1119/1.4994835"""

    ref = copy(com) if kwargs.get('ref') is None else kwargs['ref'] # I's original origin
    r = origin - ref # vector from initial ref to new ref
    c = com - ref # vector from initial reference to com

    # Inertia tensor rotation
    if q is not None:
        rotmat = np.tensordot(ntransform(np.eye(3), q, origin), np.eye(3), axes=[1, 0])
        moi = rotmat @ (moi @ rotmat.T)
        r = transform(r, q, invert=True)
        c = transform(c, q, invert=True)

    if np.any(r != np.zeros(3, float)):


        def relational_matrix(a:np.ndarray, b:np.ndarray) -> np.ndarray:
            """Calculate relational matrix, used for applying parallel axis effect."""

            relmat = np.zeros((3,3), float)

            relmat[0,0] = a[1]*b[1] + a[2]*b[2]
            relmat[0,1] = -0.5*(a[0]*b[1] + a[1]*b[0])
            relmat[0,2] = -0.5*(a[0]*b[2] + a[2]*b[0])
            relmat[1,1] = a[0]*b[0] + a[2]*b[2]
            relmat[1,2] = -0.5*(a[1]*b[2] + a[2]*b[1])
            relmat[2,2] = a[0]*b[0] + a[1]*b[1]

            return relmat + relmat.T - np.diag(np.diag(relmat))


        moi += m*(relational_matrix(r, r) - 2*relational_matrix(r, c))

    return moi
