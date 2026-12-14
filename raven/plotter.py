"""Various plotting functions."""

from os import pardir
from os import path
from copy import copy
import pyvista as pv
import numpy as np

from .vectors import transform, ntransform, quaternion2rotation_matrix, hamilton, quaternion2axis_angle
from .bodies import Planet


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
                                     scale=lengths[k]),
                            opacity=0.2,
                            color='red',
                            name=k + "_omega")

            pl.camera.clipping_range = (1e-3, 1e12)


    pl.add_timer_event(max_steps=1e6, duration=round(1000 / freq), callback=callback)
    pl.show()


def animated_gif(results:dict, **kwargs):
    """Generates a .gif animation and saves at inputted filepath."""

    # ask for filepath, keep asking till get a valid result
    while True:
        filepath = input("Save path (inc. extension): ")
        if not path.exists(path.abspath(path.join(filepath, pardir))):
            print("Parent directory must exist.")
            continue
        if path.exists(filepath) and input("File exists. Overwrite? (y/n): ").lower() != 'y':
            print("Please choose another path.")
            continue

        break

    # generate the gif and save
    pv.set_plot_theme('dark')
    pl = pv.Plotter(off_screen=True)

    cpos = pv.CameraPosition(position=(0.05, 0.2, 0.05),
                             focal_point=(-0.05, 0.0, 0.0),
                             viewup=(0.0, 0.0, 1.0))

    pl.camera_position = cpos
    show_omega = False if not kwargs.get('show_omega') else kwargs['show_omega']
    root = results['runtime']['root_frame'].split('/')
    nframes = len(results['runtime']['t'])
    xr = np.zeros((nframes, 3))
    qr = np.tile(np.array([1., 0., 0., 0.]), (nframes, 1))
    if root[0] in results['bodies']:
        b_root = results['bodies'][root[0]]
        xr = b_root.state.x_root
        if root[1] == 'fixed':
            qr = b_root.state.q
        elif isinstance(b_root, Planet):
            qr = np.tile(b_root.q_pci, (nframes, 1))

    actors, lengths = {}, {}
    for k, b in results['bodies'].items():
        actors.update({k:pl.add_mesh(b.get_mesh(), color=b.colour)})
        lengths.update({k:actors[k].length})

    pl.open_gif(filepath)
    affine_matrix = np.identity(4, float)
    for n in range(nframes):

        pl.add_text(text=f"Time: {results['runtime']['t'][n]:0.3f} s", name='timer')

        for k, b in results['bodies'].items():
            q = hamilton(qr[n]*np.array([1., -1., -1., -1.]), b.state.q[n])
            affine_matrix[:3, :3] = quaternion2rotation_matrix(q)
            affine_matrix[:3, 3] = transform(b.state.x_root[n], qr[n], xr[n], invert=True)
            actors[k].user_matrix=copy(affine_matrix)

            if show_omega:
                pl.add_mesh(pv.Arrow(start=b.state.x[n],
                                     direction=transform(b.state.omega[n], b.state.q[n]),
                                     scale=0.6*lengths[k]),
                            opacity=0.2,
                            color='red',
                            name=k + "_omega")

            print(f"rendering frame {n} / {nframes}\t", end='\r', flush=True)
            pl.write_frame()

    pl.close()
    print(f" done.\nFile saved at {filepath}")


class TrajectoryPlotter:
    """Draws trajectory and holds parameter state."""

    # FIXME: allow inertial frame with non planet rigid body
    # TODO: allow selection of root body from drop down menu
    # TODO: scale body from centre of mass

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

        self.sargs = dict(vertical=True,
                          height=0.6,
                          width=0.05,
                          position_x=0.05,
                          position_y=0.25,
                          title_font_size=20,
                          label_font_size=12,
                          n_labels=4,
                          fmt='{0:.1f}')

    def __call__(self, param, value, plotter:pv.Plotter):
        self.params[param] = value

        # rescale appropriate meshes if desired

        # TODO: scale mesh about current CoM
        # FIXME: draw trajectory from CoM
        if param == 'scale_factor':
            tform = pv.Transform().scale(value, point=b.state.x[self.n])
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
            line['|v|'] = np.linalg.norm(v, axis=1)
            pl.add_mesh(line.tube(radius=self.params['thickness']),
                        scalars='|v|',
                        cmap='viridis',
                        name=k + "_line",
                        scalar_bar_args=self.sargs)


def plot_trajectories(results:dict, **defaults) -> None:
    """Plots trajectories with dynamic line thickness and progress slider."""

    scrubber = TrajectoryPlotter(results, **defaults)
    pv.set_plot_theme('dark')
    pl = pv.Plotter()

    pl.add_slider_widget(callback=lambda value:scrubber('progress', value, pl),
                         rng=[0, 100],
                         value=100,
                         title='Progress (%)',
                         pointa=(0.02, 0.1),
                         pointb=(0.32, 0.1),
                         style='modern')

    pl.add_slider_widget(callback=lambda value: scrubber('thickness', value, pl),
                         rng=[1e3, 1e6],
                         value=80e3,
                         title='Line thickness (m)',
                         pointa=(0.34 ,0.1),
                         pointb=(0.65, 0.1),
                         style='modern')

    pl.add_slider_widget(callback=lambda value: scrubber('scale_factor', value, pl),
                         rng=[1.0, 1e6],
                         value=1.0,
                         title='Body scale',
                         pointa=(0.67, 0.1),
                         pointb=(0.98, 0.1),
                         style='modern')

    pl.show()
