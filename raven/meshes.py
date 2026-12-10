"""Contains functions for creating primitives."""

from math import pi
from copy import copy
import numpy as np
from numpy.linalg import norm
import stl
import pyvista as pv

from .vectors import ntransform


class Mesh(stl.mesh.Mesh):
    """Inherits numpy-stl mesh, but also stores polydata fields.
    
    To load a .stl file:
    - create the mesh with Mesh.load_file(path:str)

    To build from a primitive:
    - create the mesh with Mesh(pts=<pts>, tris=<tris>)
    
    To build a mesh:
    - call init with data and named fields 'pts', 'tris'

    Please note: unit is assumed metres.
    """


    def __init__(self, data:np.ndarray=np.zeros(1), calculate_normals:bool=True, **kwargs):
        """Create a mesh from points and triangles."""

        self.pts = kwargs.get('pts')
        self.tris = kwargs.get('tris')

        # if this was called by load_file, won't have pts, tris
        if self.pts is None:
            super().__init__(data, calculate_normals, **kwargs)
            self.polydata()

        elif self.pts is not None and self.tris is not None:
            data = np.zeros(len(self.tris), dtype=stl.mesh.Mesh.dtype)
            for i, t in enumerate(self.tris):
                data['vectors'][i] = np.array([self.pts[t[0]], self.pts[t[1]], self.pts[t[2]]])

            super().__init__(data)
            self.faces = np.zeros(0, int)
            for tri in self.tris:
                self.faces = np.hstack((self.faces, np.r_[3, tri]))


    @classmethod
    def load_file(cls, path):
        """Creates a Mesh from an stl filepath."""

        return super().from_file(path)


    def polydata(self):
        """Calculate faces array from stl mesh."""

        self.pts = np.unique(copy(self.vectors).reshape(-1, 3), axis=0)
        self.faces = np.zeros((4*self.vectors.shape[0]), dtype=int)
        self.faces[0::4] = 3

        for i, t in enumerate(self.vectors):
            # this is faster than using .all(axis == 1)
            self.faces[4*i + 1:4*i + 4] = np.r_[np.flatnonzero((self.pts[:,0] == t[0,0]) & (self.pts[:,1] == t[0,1]) & (self.pts[:,2] == t[0,2])),
                                                np.flatnonzero((self.pts[:,0] == t[1,0]) & (self.pts[:,1] == t[1,1]) & (self.pts[:,2] == t[1,2])),
                                                np.flatnonzero((self.pts[:,0] == t[2,0]) & (self.pts[:,1] == t[2,1]) & (self.pts[:,2] == t[2,2]))]


    def move(self, q:np.ndarray=np.array([1, 0, 0, 0]), origin:np.ndarray=np.zeros(3), translation:np.ndarray=np.zeros(3)) -> None:
        """Moves the mesh, given some rotation and translation.

        - q is the attitude rotation
        - origin is the origin of the rotation (parent frame)
        - translation is the translation vector (parent frame)"""

        # rotate the points, rotate the polydata
        ang = -2*np.arccos(q[0])
        axis = np.array([1, 0, 0]) if np.all(q[1:] == 0) else (q[1:] / norm(q[1:]))
        super().rotate(axis=axis, theta=ang, point=origin)
        super().translate(translation)
        self.pts = ntransform(self.pts, q, origin=translation) # XXX: how to specify centre of rotation?


def conic(r_outer_root:float, r_outer_end:float, r_inner_root:float, r_inner_end:float, length:float, ang_deg:float=360.0, res:int=4) -> Mesh:
    """Returns a Conic primitive."""

    ang = np.deg2rad(ang_deg)

    if r_inner_root > r_outer_root or r_inner_end > r_outer_end:
        raise ValueError("Mesh cannot intersect itself")

    if any((r < 0 for r in (r_outer_root, r_inner_root, r_outer_end, r_inner_end))):
        raise ValueError("Mesh dimensions cannot be negative")

    if length <= 0 or not 0 < ang <= 2*pi:
        raise ValueError

    closed = ang == 2*pi
    theta = np.arange(0, ang, ang / res) if closed else np.linspace(0, ang, res)
    ind = {'inner_root':[], 'inner_end':[]}

    ind.update({'outer_root':list(range(res if r_outer_root > 0 else 1))})

    if r_outer_root == 0:
        ind.update({'outer_root':[0,]})
        pts = np.zeros(3)
    else:
        ind.update({'outer_root':list(range(res))})
        pts = np.zeros((res, 3))
        pts[:, 1] = r_outer_root*np.sin(theta)
        pts[:, 2] = r_outer_root*np.cos(theta)

    if r_inner_root == r_outer_root:
        ind.update({'inner_root':ind['outer_root']})
    else:
        start = ind['outer_root'][-1] + 1
        n = 1 if r_inner_root == 0 else res
        ind.update({'inner_root':list(range(start, start + n))})
        pts_inner_root = np.zeros((n, 3))
        pts_inner_root[:, 1] = r_inner_root*np.sin(theta[:n])
        pts_inner_root[:, 2] = r_inner_root*np.cos(theta[:n])
        pts = np.vstack((pts, pts_inner_root))

    if r_outer_end == 0:
        ind.update({'outer_end':[ind['inner_root'][-1] + 1,]})
        pts = np.vstack((pts, np.array([-length, 0, 0])))
    else:
        start = ind['inner_root'][-1] + 1
        ind.update({'outer_end':list(range(start, start + res))})
        pts_outer_end = np.zeros((res, 3))
        pts_outer_end[:, 0] -= length
        pts_outer_end[:, 1] = r_outer_end*np.sin(theta)
        pts_outer_end[:, 2] = r_outer_end*np.cos(theta)
        pts = np.vstack((pts, pts_outer_end))

    if r_inner_end == r_outer_end:
        ind.update({'inner_end':ind['outer_end']})
    else:
        start = ind['outer_end'][-1] + 1
        n = 1 if r_inner_end == 0 else res
        ind.update({'inner_end':list(range(start, start + n))})
        pts_inner_end = np.zeros((n, 3))
        pts_inner_end[:, 0] -= length
        pts_inner_end[:, 1] = r_inner_end*np.sin(theta[:n])
        pts_inner_end[:, 2] = r_inner_end*np.cos(theta[:n])
        pts = np.vstack((pts, pts_inner_end))

    # root face:
    a = len(ind['outer_root'])
    b = len(ind['inner_root'])
    c = len(ind['outer_end'])
    d = len(ind['inner_end'])

    tris = []

    # root face
    if r_inner_root != r_outer_root and r_outer_root > 0:
        for i in range(a - (0 if closed else 1)):
            tris.append((ind['outer_root'][i], ind['inner_root'][i % b], ind['outer_root'][(i + 1) % a]))
            if b > 1:
                tris.append((ind['inner_root'][i % b], ind['inner_root'][(i + 1) % b], ind['outer_root'][(i + 1) % a]))
    # end face
    if r_inner_end != r_outer_end and r_outer_end > 0:
        for i in range(c - (0 if closed else 1)):
            tris.append((ind['outer_end'][(i + 1) % c], ind['inner_end'][i % d], ind['outer_end'][i]))
            if d > 1:
                tris.append((ind['outer_end'][(i + 1) % c], ind['inner_end'][(i + 1) % d], ind['inner_end'][i % d]))
    # outer wall:
    for i in range(max(a, c) - (0 if closed else 1)):
        if a > 1:
            tris.append((ind['outer_root'][(i + 1) % a], ind['outer_end'][(i + 1) % c], ind['outer_root'][i % a]))
        if c > 1:
            tris.append((ind['outer_end'][(i + 1) % c], ind['outer_end'][i % c], ind['outer_root'][i % a]))
    # inner wall:
    for i in range(max(b, d) - (0 if closed else 1)):
        if b > 1:
            tris.append((ind['inner_root'][i % b], ind['inner_end'][(i + 1) % d], ind['inner_root'][(i + 1) % b]))
        if d > 1:
            tris.append((ind['inner_root'][i % b], ind['inner_end'][i % d], ind['inner_end'][(i + 1) % d]))

    if ang < 2*pi:
        for i in [0, -1]:

            m = 0
            if r_inner_root != r_outer_root:
                tris.append([ind['outer_root'][i], ind['inner_root'][i], ind['outer_end'][i]])
                m += 1

                if r_inner_end != r_outer_end:
                    tris.append([ind['inner_root'][i], ind['inner_end'][i], ind['outer_end'][i]])
                    m += 1
            else:
                tris.append([ind['outer_root'][i], ind['inner_end'][i], ind['outer_end'][i]])
                m += 1

            if i == 0:
                for t in tris[-m:]:
                    t.reverse()

    return Mesh(pts=pts, tris=tris)


def rectangular_prism(x:float, y:float, z:float) -> Mesh:
    """Creates a rectangular prism, with specified widths.
    
    The root frame sits at the centre of the +x face."""

    pts = np.array([[0.0, y / 2, z / 2],
                    [0.0, -y / 2, z / 2],
                    [0.0, -y / 2, -z / 2],
                    [0.0, y / 2, -z / 2],
                    [-x, y / 2, z / 2],
                    [-x, -y / 2, z / 2],
                    [-x, -y / 2, -z / 2],
                    [-x, y / 2, -z / 2]])

    tris = []
    tris.append([0, 1, 2])
    tris.append([2, 3, 0])
    tris.append([6, 5, 4])
    tris.append([4, 7, 6])

    for i in range(4):
        tris.append([i, i + 4, ((i + 1) % 4) + 4])
        tris.append([((i + 1) % 4) + 4, (i + 1) % 4, i])

    return Mesh(pts=pts, tris=tris)


def inspect_mesh(mesh:Mesh, plot_normals:bool=False) -> None:
    """Plots a mesh and shows key information."""


    def formatarray(arr:np.ndarray, precision:int) -> str:
        """Formats an array into a nicely aligned string."""

        if arr.ndim == 1:
            arr = arr.reshape((1, -1))

        fmt = ""
        for i, row in enumerate(arr):
            fmt += "["
            for j, el in enumerate(row):
                fmt += str(round(el, precision))
                if j + 1 < row.size:
                    fmt += ", "

            fmt += "]"

            if i + 1 < arr.shape[0]:
                fmt += '\n'

        return fmt

    mesh.rotate(q=np.array([0.707106781, 0, 0.707106781, 0]))
    mesh.translate(translation=np.array([5, 0, 0]))

    pv.set_plot_theme('dark')
    pl = pv.Plotter()
    closed = mesh.is_closed(exact=True)

    print(f"Watertight: {closed}")
    if closed:
        vol, com, moi = mesh.get_mass_properties()

        print(f"Volume (m^3)\n-----------------\n{vol:0.6f} m^3\n")
        print(f"Centre of Mass (m)\n-----------------\n{formatarray(com, precision=3)}\n")
        print(f"Moment of Inertia (kgm^2)\n-----------------\n{formatarray(moi, precision=3)}\n")

        # show com as small sphere
        com_sphere = pv.Sphere(radius=0.05, center=com)
        pl.add_mesh(com_sphere, color='yellow')

    # plot face normals
    if plot_normals:
        norms = mesh.get_unit_normals()

        for i, n in enumerate(norms):
            n_arrow = pv.Arrow(start=mesh.centroids[i], direction=n, scale=0.1)
            pl.add_mesh(n_arrow, color='red')

    # TODO: use pyvista.PolyDataFilters.plot_normals()
    # https://docs.pyvista.org/api/core/_autosummary/pyvista.polydatafilters.plot_normals
    
    mesh_pd = pv.PolyData(mesh.pts, mesh.faces)
    pl.add_mesh(mesh_pd, show_edges=True, opacity=0.2)
    pl.add_axes(interactive=True)
    pl.add_axes_at_origin()
    pl.add_text(f"Points: {len(mesh.pts)}, tris: {round(len(mesh.faces) / 4)}")
    pl.show()


# inspect_mesh(conic(r_outer_root=0.3,
#                    r_outer_end=0.5,
#                    r_inner_root=0.0,
#                    r_inner_end=0.3,
#                    length=1.0,
#                    density=1000.0,
#                    ang_deg=90.0,
#                    res=10), plot_normals=True)

# inspect_mesh(conic(r_outer_root=0.5,
#                    r_outer_end=0.5,
#                    r_inner_root=0.0,
#                    r_inner_end=0.0,
#                    length=1.0,
#                    density=1.0,
#                    res=10))

# inspect_mesh(Mesh.load_file(path='/home/delta-v/Desktop/firecrest_thrust_chamber.stl'))
