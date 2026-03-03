import numpy as np
from quadtree import QuadTree
from Body import Body
def _bounds(p):
    mn, mx = p.min(0), p.max(0); s = max(mx[0] - mn[0], mx[1] - mn[1]); s = 1.0 if s == 0 else s; pad = 0.1 * s + 1.0; size = s + 2 * pad; c = (mn + mx) / 2
    return (float(c[0] - size/2), float(c[1] - size/2), float(size), float(size))
def _build_tree(pos, mass, cap=4):
    qt = QuadTree(_bounds(pos), cap); [qt.insert({'pos': pos[i], 'mass': float(mass[i]), 'index': i, 'radius': 0}) for i in range(len(pos))]; qt.recalc(); return qt
def _acc_bh_iter(pos, mass, G, theta, particle_tree):
    n = len(pos); a = np.zeros((n, 2), dtype=float)
    for i in range(n):
        bx, by = float(pos[i,0]), float(pos[i,1]); node_stack = [particle_tree]; ax = ay = 0.0
        while node_stack:
            node = node_stack.pop()
            if node.total_mass == 0: continue
            dx = node.center_of_mass[0] - bx; dy = node.center_of_mass[1] - by; dist = (dx*dx + dy*dy) ** 0.5 + 1e-9; w = node.boundary[2]
            if node.divided:
                if w / dist < theta: s = (G * node.total_mass) / (dist**3); ax += s * dx; ay += s * dy
                else: node_stack.extend([node.nw, node.ne, node.sw, node.se])
            else:
                for b in node.bodies:
                    j = b['index']; bx_child = b['pos'][0]; by_child = b['pos'][1]
                    if j == i: continue
                    rx = bx_child - bx; ry = by_child - by; d = (rx*rx + ry*ry) ** 0.5 + 1e-9; s = (G * b['mass']) / (d**3); ax += s * rx; ay += s * ry
        a[i,0] = ax; a[i,1] = ay
    return a
def _acc_pairwise_ignore(pos, mass, G, ignore=0):
    n = len(pos); a = np.zeros((n,2))
    for i in range(n):
        r = pos - pos[i]; d2 = (r[:,0]**2 + r[:,1]**2); d2[i] = 1.0; invd3 = (d2 + 1e-18) ** (-1.5); s = (G * mass)[:,None] * invd3[:,None]; s[i] = 0
        if ignore is not None and 0 <= ignore < n: s[ignore] = 0
        a[i] = (s * r).sum(0)
    return a
def _leapfrog_step(pos, vel, mass, dt, G, theta):
    particle_tree = _build_tree(pos, mass, 4)
    a = _acc_bh_iter(pos, mass, G, theta, particle_tree); vel += 0.5 * dt * a; pos += dt * vel
    particle_tree = _build_tree(pos, mass, 4)
    a2 = _acc_bh_iter(pos, mass, G, theta, particle_tree); vel += 0.5 * dt * a2; return a2, particle_tree
def compute_orbital_motion(bodies, dt, screen, offset, zoom, G, qt_view, mode):
    import Utilities; pos = np.array([b.position for b in bodies], dtype=float); vel = np.array([b.velocity for b in bodies], dtype=float); mass = np.array([b.mass for b in bodies], dtype=float)
    acc, particle_tree = _leapfrog_step(pos, vel, mass, dt, G, Utilities.theta)
    for i, b in enumerate(bodies): b.position = pos[i]; b.velocity = vel[i]
    vis_acc = _acc_pairwise_ignore(pos, mass, G, ignore=0) if mode == 1 else acc
    return vis_acc, particle_tree