"""Contains functions for creating primitives."""

from math import pi
from copy import copy

import numpy as np
import stl
import pyvista as pv


def conic(r_outer_root:float, r_outer_end:float, r_inner_root:float, r_inner_end:float, length:float, density:float, ang:float=2*pi, res:int=4) -> dict:
    """Returns a Conic primitive."""
    
    # TODO: raise exception for zero volume

    if r_inner_root > r_outer_root or r_inner_end > r_outer_end:
        raise ValueError("Mesh cannot intersect itself")

    if any((r < 0 for r in (r_outer_root, r_inner_root, r_outer_end, r_inner_end))):
        raise ValueError("Mesh dimensions cannot be negative")

    if density <= 0 or length <= 0 or not 0 < ang <= 2*pi:
        raise ValueError

    closed = ang == 2*pi
    theta = np.arange(0, ang, ang / res) if closed else np.linspace(0, ang, res)
    ind = {'inner_root':[], 'inner_end':[]}

    # outer root (make a single point if r_outer_root == 0)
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
                tris.append((['inner_root'][i % b], ind['inner_root'][(i + 1) % b], ind['outer_root'][(i + 1) % a]))
    # end face
    if r_inner_end != r_outer_end and r_outer_end > 0:
        for i in range(c - (0 if closed else 1)):
            # tris.append((ind['outer_end'][i], ind['inner_end'][(i + 1) % d], ind['inner_end'][i % d]))
            tris.append((ind['outer_end'][(i + 1) % c], ind['inner_end'][i % d], ind['outer_end'][i]))
            if d > 1:
                # tris.append((ind['outer_end'][(i + 1) % c], ind['inner_end'][(i + 1) % d], ind['outer_end'][i]))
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

    faces = np.array(0)
    for tri in tris:
        faces = np.hstack((np.r_[len(tri), tri], faces))

    return {'stl':create_mesh(pts=pts, tris=tris), 'pv':pv.PolyData(pts, faces)}


def create_mesh(pts:np.ndarray, tris:list[tuple]) -> stl.mesh:
    """Creates a mesh from vectors and triangles."""

    data = np.zeros(len(tris), dtype=stl.mesh.Mesh.dtype)

    for i, t in enumerate(tris):
        data['vectors'][i] = np.array([pts[t[0]], pts[t[1]], pts[t[2]]])

    return stl.mesh.Mesh(data)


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

        if i + 1 < np.shape(arr)[0]:
            fmt += '\n'

    return fmt

def inspect_mesh(mesh:dict, plot_normals:bool=False) -> None:
    """See if the mesh was made correctly."""

    pv.set_plot_theme('dark')
    pl = pv.Plotter()

    m = mesh['stl']

    closed = m.is_closed(exact=True)
    print(f"Watertight: {closed}")
    if closed:
        vol, com, moi = m.get_mass_properties()

        print(f"Volume (m^3)\n-----------------\n{vol:0.6f} m^3\n")
        print(f"Centre of Mass (m)\n-----------------\n{formatarray(com, precision=3)}\n")
        print(f"Moment of Inertia (kgm^2)\n-----------------\n{formatarray(moi, precision=3)}\n")


        # show com as small sphere
        com_sphere = pv.Sphere(radius=0.05, center=com)
        pl.add_mesh(com_sphere, color='yellow')

    # plot face normals
    if plot_normals:
        norms = mesh['stl'].get_unit_normals()
        centroid = copy(mesh['stl'].centroids)

        for i, n in enumerate(norms):
            n_arrow = pv.Arrow(start=centroid[i], direction=n, scale=0.1)
            pl.add_mesh(n_arrow, color='red')

    pl.add_mesh(mesh['pv'], show_edges=True, opacity=0.2)
    pl.add_axes(interactive=True)
    pl.show()


inspect_mesh(conic(r_outer_root=0.3,
                   r_outer_end=0.5,
                   r_inner_root=0.0,
                   r_inner_end=0.0,
                   length=1.0,
                   density=1000.0,
                   ang=pi,
                   res=10), plot_normals=True)
