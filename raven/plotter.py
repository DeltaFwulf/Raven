"""Various plotting functions."""

from copy import copy
import pyvista as pv
import numpy as np
from numpy.linalg import norm

from .vectors import transform, ntransform, quaternion2rotation_matrix, hamilton, quaternion2axis_angle
from .bodies import Planet

# TODO: calculate the best camera position based on root body
def animate(results:dict, **kwargs) -> None:
    """Animates results from a given frame of reference.
    
    freq specifies the frames per second"""

    pv.set_plot_theme('dark')
    pl = pv.Plotter()
    freq = 30 if not kwargs.get('freq') else kwargs['freq']
    show_omega = False if not kwargs.get('show_omega') else kwargs['show_omega']
    root = results['runtime']['root_frame'].split('/')
    nsteps = len(results['runtime']['t'])
    xr = np.zeros((nsteps, 3))
    qr = np.tile(np.array([1., 0., 0., 0.]), (nsteps, 1))
    if root[0] in results['bodies']:
        b_root = results['bodies'][root[0]]
        xr = b_root.state.x_root
        if root[1] == 'fixed':
            qr = b_root.state.q
        elif isinstance(b_root, Planet):
            qr = np.tile(b_root.q_pci, (nsteps, 1))

    actors, lengths = {}, {}
    for k, b in results['bodies'].items():
        actors.update({k:pl.add_mesh(b.get_mesh(), color=b.colour)})
        lengths.update({k:actors[k].length})

    affine_matrix = np.identity(4, float)


    def callback(n) -> None:
        n = n % nsteps
        pl.add_text(text=f"Time: {results['runtime']['t'][n]:0.3f} s", name='timer')

        for k, b in results['bodies'].items():
            q = hamilton(qr[n]*np.array([1., -1., -1., -1.]), b.state.q[n])
            affine_matrix[:3, :3] = quaternion2rotation_matrix(q)
            affine_matrix[:3, 3] = transform(b.state.x_root[n], qr[n], xr[n], invert=True)
            actors[k].user_matrix=copy(affine_matrix)

            if show_omega:
                pl.add_mesh(pv.Arrow(start=b.state.x[n],
                                     direction=transform(b.state.omega[n], b.state.q[n]),
                                     scale=lengths[k]*norm(b.state.omega[n])),
                            opacity=0.2,
                            name=k + "_omega")

            pl.camera.clipping_range = (1e-3, 1e12)


    pl.add_timer_event(max_steps=1e6, duration=round(1000 / freq), callback=callback)
    pl.show()


# TODO: allow switching of root body in plot
class TrajectoryPlotter:
    """Draws trajectory and holds parameter state."""

    def __init__(self, results:dict):
        self.params = {'progress':1.0, 'thickness':2e4, 'scale_factor':1.0} # plot parameters
        self.runtime = results['runtime']
        self.bodies = results['bodies']
        self.meshes = {}
        for k, b, in self.bodies.items():
            self.meshes.update({k:b.get_mesh()})

        root_frame = self.runtime['root_frame'].split('/')
        self.root_body = self.bodies.get(root_frame[0])
        if self.root_body is None and self.runtime['root_frame'] != 'universal':
            raise ValueError("Invalid root frame given.")

        self.root_orientation = root_frame[-1]
        self.n_max = len(self.runtime['t'])


    def __call__(self, param, value, plotter:pv.Plotter):
        self.params[param] = value

        # rescale appropriate meshes if desired
        if param == 'scale_factor':
            tform = pv.Transform().scale(value)
            for k, b in self.bodies.items():
                if isinstance(b, Planet):
                    continue
                self.meshes.update({k:b.get_mesh().transform(tform, inplace=True)})

        self.update(plotter)


    def update(self, pl:pv.Plotter):
        """Scrubs through results timeline, plots state at given fraction of total time."""

        n = max(2, round(self.n_max*self.params['progress'] / 100.0))
        with_root = self.root_body is not None
        fixed = with_root and self.root_orientation == 'fixed'

        if with_root:
            qr = self.root_body.state.q[:n, :] if fixed else np.tile(self.root_body.q_pci, (n, 1))
            xr = self.root_body.state.x[:n, :]
            vr = self.root_body.state.v[:n, :]
        else:
            qr = np.tile(np.array([1., 0., 0., 0.]), (n, 1))
            xr = np.zeros((n, 3))
            vr = np.zeros((n, 3))

        for k, b in self.bodies.items():
            # Draw trajectories of all non-root bodies up to current step
            pts = ntransform(b.state.x[:n, :], qr, xr, invert=True)
            v = ntransform(b.state.v[:n, :], qr, vr, invert=True)
            if fixed:
                v -= np.cross(self.root_body.state.omega[:n, :], pts)

            axis, ang = quaternion2axis_angle(hamilton(qr[-1], b.state.q[n-1]))
            tform = pv.Transform().rotate_vector(axis, np.rad2deg(ang)).translate(pts[-1])
            pd = self.meshes[k].transform(tform, inplace=False)
            pl.add_mesh(pd, color=b.colour, name=k + "_shape")
            if b is self.root_body:
                continue

            line = pv.MultipleLines(points=pts)
            line['v_mag'] = np.linalg.norm(v, axis=1)
            pl.add_mesh(line.tube(radius=self.params['thickness']),
                        scalars='v_mag',
                        cmap='viridis',
                        name=k + "_line")


def plot_trajectories(results:dict, **defaults) -> None:
    """Plots trajectories with dynamic line thickness and progress slider."""

    scrubber = TrajectoryPlotter(results, **defaults)
    pv.set_plot_theme('dark')
    pl = pv.Plotter()

    pl.add_slider_widget(callback=lambda value:scrubber('progress', value, pl),
                         rng=[0, 100],
                         value=100,
                         title='Progress (%)',
                         pointa=(0.05, 0.4),
                         pointb=(0.25, 0.4),
                         style='modern')

    pl.add_slider_widget(callback=lambda value: scrubber('thickness', value, pl),
                         rng=[1e3, 1e6],
                         value=20e3,
                         title='Line thickness (m)',
                         pointa=(0.05 ,0.25),
                         pointb=(0.25, 0.25),
                         style='modern')

    pl.add_slider_widget(callback=lambda value: scrubber('scale_factor', value, pl),
                         rng=[1.0, 1e6],
                         value=1.0,
                         title='Body scale',
                         pointa=(0.05, 0.1),
                         pointb=(0.25, 0.1),
                         style='modern')

    pl.show()
