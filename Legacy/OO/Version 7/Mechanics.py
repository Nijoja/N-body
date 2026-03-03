import numpy as np
from Leapfrog import Leapfrog
def _acc_pairwise_ignore(pos, mass, G, ignore=0):
    n = len(pos); a = np.zeros((n,2))
    for i in range(n):
        r = pos - pos[i]; d2 = (r[:,0]**2 + r[:,1]**2); d2[i] = 1.0; invd3 = (d2 + 1e-18) ** (-1.5); s = (G * mass)[:,None] * invd3[:,None]; s[i] = 0
        if ignore is not None and 0 <= ignore < n: s[ignore] = 0
        a[i] = (s * r).sum(0)
    return a
def compute_orbital_motion(bodies, dt, screen, offset, zoom, G, qt_view, mode):
    import Utilities
    if qt_view is None or not hasattr(qt_view, 'step'):
        qt_view = Leapfrog(G, Utilities.theta, cap=4, soft=1e-6); qt_view.reset(bodies)
    else:
        qt_view.G = float(G); qt_view.theta = float(Utilities.theta)
        if qt_view.pos is None or len(qt_view.pos) != len(bodies): qt_view.reset(bodies)
    acc, particle_tree = qt_view.step(dt); qt_view.sync(bodies)
    vis_acc = _acc_pairwise_ignore(qt_view.pos, qt_view.mass, G, ignore=0) if mode == 1 else acc
    return vis_acc, particle_tree