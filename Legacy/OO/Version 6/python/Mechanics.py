import numpy as np
from quadtree import QuadTree
from Body import Body

def _bounds(p):
    mn, mx = p.min(0), p.max(0)
    s = max(mx[0] - mn[0], mx[1] - mn[1]); s = 1.0 if s == 0 else s
    pad = 0.1 * s + 1.0; size = s + 2 * pad; c = (mn + mx) / 2
    return (float(c[0] - size/2), float(c[1] - size/2), float(size), float(size))

def _build_tree(pos, mass, cap=4):
    qt = QuadTree(_bounds(pos), cap)
    for i in range(len(pos)):
        qt.insert({'pos': pos[i], 'mass': float(mass[i]), 'index': i, 'radius': 0})
    qt.recalc()
    return qt

def _acc_bh_iter(pos, mass, G, theta):
    n = len(pos); a = np.zeros((n, 2), dtype=float)
    qt = _build_tree(pos, mass, 4)
    for i in range(n):
        bx, by = float(pos[i,0]), float(pos[i,1])
        st = [qt]; ax = ay = 0.0
        while st:
            node = st.pop()
            if node.total_mass == 0: continue
            dx = node.center_of_mass[0] - bx; dy = node.center_of_mass[1] - by
            dist = (dx*dx + dy*dy) ** 0.5 + 1e-9
            w = node.boundary[2]
            if node.divided:
                if w / dist < theta:
                    s = (G * node.total_mass) / (dist**3)
                    ax += s * dx; ay += s * dy
                else:
                    st.append(node.nw); st.append(node.ne); st.append(node.sw); st.append(node.se)
            else:
                for b in node.bodies:
                    j = b['index']
                    if j == i: continue
                    rx = b['pos'][0] - bx; ry = b['pos'][1] - by
                    d = (rx*rx + ry*ry) ** 0.5 + 1e-9
                    s = (G * b['mass']) / (d**3)
                    ax += s * rx; ay += s * ry
        a[i,0] = ax; a[i,1] = ay
    return a, qt

def _acc_pairwise_ignore(pos, mass, G, ignore=0):
    # Exclude 'ignore' index as a SOURCE of gravity for visualization (e.g., ignore Sun in mode 1)
    n = len(pos); a = np.zeros((n,2))
    for i in range(n):
        r = pos - pos[i]
        d2 = (r[:,0]**2 + r[:,1]**2)
        d2[i] = 1.0
        invd3 = (d2 + 1e-18) ** (-1.5)
        s = (G * mass)[:,None] * invd3[:,None]
        s[i] = 0
        if ignore is not None and 0 <= ignore < n:
            s[ignore] = 0  # remove Sun (index 0) as a source for all planets
        a[i] = (s * r).sum(0)
    return a

def _leapfrog_step(pos, vel, mass, dt, G, theta):
    a, _ = _acc_bh_iter(pos, mass, G, theta)
    vel += 0.5 * dt * a
    pos += dt * vel
    a2, qt = _acc_bh_iter(pos, mass, G, theta)
    vel += 0.5 * dt * a2
    return a2, qt

def compute_orbital_motion(bodies, dt, screen, offset, zoom, G, qt_view, mode):
    n = len(bodies)
    pos = np.array([b.position for b in bodies], dtype=float)
    vel = np.array([b.velocity for b in bodies], dtype=float)
    mass = np.array([b.mass for b in bodies], dtype=float)
    theta = 0.5 if mode == 1 else 0.9

    acc, qt_phys = _leapfrog_step(pos, vel, mass, dt, G, theta)

    for i, b in enumerate(bodies):
        b.position = pos[i]; b.velocity = vel[i]

    qt_view.clear()
    for b in bodies: qt_view.insert(b.to_dict())

    if mode == 1:
        # For vectors in Mode 1, exclude the Sun as a source so arrows show perturbations only
        acc_vis = _acc_pairwise_ignore(pos, mass, G, ignore=0)
        return acc_vis
    return acc