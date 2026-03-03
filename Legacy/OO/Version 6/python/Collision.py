import numpy as np
from Body import Body
import Utilities

def detect_collisions(bodies, qt):
    pairs = set()
    for b in bodies:
        r = (b.position[0]-b.radius*2, b.position[1]-b.radius*2, b.radius*4, b.radius*4)
        for o in qt.query(r):
            if o['index'] == b.index: continue
            if np.dot(b.position-o['pos'], b.position-o['pos']) < (b.radius+o['radius'])**2:
                i, j = (b.index, o['index'])
                pairs.add((i, j) if i < j else (j, i))
    return list(pairs)

def detect_collisions_grid(bodies, cell):
    g, nb = {}, [(-1,-1),(-1,0),(-1,1),(0,-1),(0,0),(0,1),(1,-1),(1,0),(1,1)]
    for i, b in enumerate(bodies):
        cx, cy = int(np.floor(b.position[0]/cell)), int(np.floor(b.position[1]/cell))
        g.setdefault((cx, cy), []).append(i)
    pairs = set()
    for (cx, cy), idxs in g.items():
        for dx, dy in nb:
            js = g.get((cx+dx, cy+dy), [])
            for i in idxs:
                bi = bodies[i]
                for j in js:
                    if j <= i: continue
                    bj = bodies[j]
                    if np.dot(bi.position-bj.position, bi.position-bj.position) < (bi.radius+bj.radius)**2:
                        pairs.add((i, j))
    return list(pairs)

def _find(p, x):
    while p[x] != x:
        p[x] = p[p[x]]
        x = p[x]
    return x

def _union(p, r, a, b):
    a, b = _find(p, a), _find(p, b)
    if a == b: return
    if r[a] < r[b]: a, b = b, a
    p[b] = a
    if r[a] == r[b]: r[a] += 1

def _merge_group(bodies, idxs):
    ms = np.array([bodies[i].mass for i in idxs]); tm = float(ms.sum())
    pos = sum(bodies[i].mass*bodies[i].position for i in idxs) / tm
    vel = sum(bodies[i].mass*bodies[i].velocity for i in idxs) / tm
    col = tuple(int(sum(bodies[i].color[k]*bodies[i].mass for i in idxs)/tm) for k in range(3))
    rad = Utilities.mass_to_radius(tm)
    rep = min(idxs)
    return rep, Body(tm, pos, vel, col, index=rep, radius=rad)

def handle_collisions(bodies, collisions, tracker, step, delay, tracked_index):
    pairs = {tuple(sorted(p)) for p in collisions}
    # add new pairs; drop stale
    for k in pairs:
        if k not in tracker: tracker[k] = step
    tracker_keys = list(tracker.keys())
    for k in tracker_keys:
        if k not in pairs: tracker.pop(k, None)
    eligible = [k for k in pairs if step - tracker[k] >= delay]
    if not eligible: return tracked_index

    nodes = set([i for a,b in eligible for i in (a,b)])
    p = {i:i for i in nodes}; r = {i:0 for i in nodes}
    for a,b in eligible: _union(p, r, a, b)
    groups = {}
    for i in nodes:
        rt = _find(p, i)
        groups.setdefault(rt, set()).add(i)

    # build new body list, remapping indices
    group_rep = {root: min(idxs) for root, idxs in groups.items()}
    group_of = {}
    for root, idxs in groups.items():
        for i in idxs: group_of[i] = root
    old_to_new = {}
    new_bodies = []
    created = set()

    for i, b in enumerate(bodies):
        if i in group_of:
            root = group_of[i]
            rep = group_rep[root]
            if rep not in created:
                rep_idx, nb = _merge_group(bodies, groups[root])
                new_bodies.append(nb)
                new_id = len(new_bodies) - 1
                for j in groups[root]: old_to_new[j] = new_id
                created.add(rep)
            # skip non-representatives
        else:
            new_bodies.append(b)
            old_to_new[i] = len(new_bodies) - 1

    for idx, b in enumerate(new_bodies): b.index = idx
    bodies[:] = new_bodies

    if tracked_index is not None and tracked_index in old_to_new:
        tracked_index = old_to_new[tracked_index]

    # rebuild tracker with remapped indices (drop self-pairs and dupes)
    new_tracker = {}
    for (a, b), t in tracker.items():
        if a in old_to_new and b in old_to_new:
            na, nb = old_to_new[a], old_to_new[b]
            if na != nb:
                k = (na, nb) if na < nb else (nb, na)
                new_tracker[k] = min(new_tracker.get(k, t), t)
    tracker.clear(); tracker.update(new_tracker)
    return tracked_index