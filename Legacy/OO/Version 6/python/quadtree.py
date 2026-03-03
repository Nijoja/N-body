import pygame, numpy as np

class QuadTree:
    def __init__(self, boundary, capacity):
        self.boundary, self.capacity = boundary, capacity
        self.bodies, self.divided = [], False
        self.total_mass, self.center_of_mass = 0.0, np.zeros(2)

    def subdivide(self):
        x, y, w, h = self.boundary
        hw, hh = w / 2, h / 2
        self.nw = QuadTree((x,       y,       hw, hh), self.capacity)
        self.ne = QuadTree((x + hw,  y,       hw, hh), self.capacity)
        self.sw = QuadTree((x,       y + hh,  hw, hh), self.capacity)
        self.se = QuadTree((x + hw,  y + hh,  hw, hh), self.capacity)
        self.divided = True
        old = self.bodies; self.bodies = []
        for b in old:
            if not (self.nw.insert(b) or self.ne.insert(b) or self.sw.insert(b) or self.se.insert(b)):
                self.bodies.append(b)

    def contains(self, body):
        x, y, w, h = self.boundary; px, py = body['pos']
        return x <= px < x + w and y <= py < y + h

    def insert(self, body):
        if not self.contains(body): return False
        if not self.divided and len(self.bodies) < self.capacity:
            self.bodies.append(body); return True
        if not self.divided: self.subdivide()
        if self.nw.insert(body) or self.ne.insert(body) or self.sw.insert(body) or self.se.insert(body): return True
        return False

    def recalc(self):
        if self.divided:
            for q in (self.nw, self.ne, self.sw, self.se): q.recalc()
            ms = np.array([q.total_mass for q in (self.nw, self.ne, self.sw, self.se)], dtype=float)
            self.total_mass = float(ms.sum())
            if self.total_mass > 0:
                cm = (self.nw.total_mass*self.nw.center_of_mass + self.ne.total_mass*self.ne.center_of_mass + self.sw.total_mass*self.sw.center_of_mass + self.se.total_mass*self.se.center_of_mass)
                self.center_of_mass = cm / self.total_mass
            else:
                self.center_of_mass = np.zeros(2)
        else:
            self.total_mass = sum(b['mass'] for b in self.bodies)
            if self.total_mass > 0:
                self.center_of_mass = sum(b['mass'] * b['pos'] for b in self.bodies) / self.total_mass
            else:
                self.center_of_mass = np.zeros(2)

    def query(self, r):
        if not self.intersects(r): return []
        found = [b for b in self.bodies if r[0] <= b['pos'][0] < r[0] + r[2] and r[1] <= b['pos'][1] < r[1] + r[3]]
        if self.divided:
            for qt in (self.nw, self.ne, self.sw, self.se): found.extend(qt.query(r))
        return found

    def intersects(self, r):
        x, y, w, h = self.boundary; rx, ry, rw, rh = r
        return not (rx > x + w or rx + rw < x or ry > y + h or ry + rh < y)

    def draw(self, screen, camera_offset, zoom):
        x, y, w, h = self.boundary
        tl = ((np.array([x, y]) - camera_offset) * zoom).astype(int)
        sz = (np.array([w, h]) * zoom).astype(int)
        pygame.draw.rect(screen, (5, 5, 5), (*tl, *sz), 1)
        if self.divided:
            for qt in (self.nw, self.ne, self.sw, self.se): qt.draw(screen, camera_offset, zoom)

    def clear(self):
        self.bodies, self.total_mass = [], 0.0
        self.center_of_mass = np.zeros(2)
        if self.divided:
            for qt in (self.nw, self.ne, self.sw, self.se): qt.clear()
            self.nw = self.ne = self.sw = self.se = None
            self.divided = False

    def compute_force(self, body, G, theta):
        if self.total_mass == 0: return np.zeros(2)
        bx, by = body['pos']; dx, dy = self.center_of_mass[0] - bx, self.center_of_mass[1] - by
        dist = (dx*dx + dy*dy) ** 0.5 + 1e-9
        w = self.boundary[2]
        if self.divided:
            if w / dist < theta:
                return (G * self.total_mass / (dist**3)) * np.array([dx, dy])
            return ( self.nw.compute_force(body, G, theta)+ self.ne.compute_force(body, G, theta)+ self.sw.compute_force(body, G, theta)+ self.se.compute_force(body, G, theta) )
        else:
            a = np.zeros(2)
            for b in self.bodies:
                if b['index'] == body['index']: continue
                rx, ry = b['pos'][0] - bx, b['pos'][1] - by
                d = (rx*rx + ry*ry) ** 0.5 + 1e-9
                a += (G * b['mass'] / (d**3)) * np.array([rx, ry])
            return a