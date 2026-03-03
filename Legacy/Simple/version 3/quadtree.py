#N. Jacobson, 1.00.04
import pygame
import numpy as np

class QuadTree:
    def __init__(self, boundary, capacity):
        self.boundary = boundary  # Boundary of the quadtree node (x, y, w, h)
        self.capacity = capacity  # Maximum number of bodies per node
        self.bodies = []  # List of bodies in the node
        self.divided = False  # Flag to check if the node is subdivided
        self.total_mass = 0
        self.center_of_mass = np.zeros(2)
    def subdivide(self):
        # Subdivide the node into four quadrants
        x, y, w, h = self.boundary
        hw, hh = w / 2, h / 2
        self.nw = QuadTree((x, y, hw, hh), self.capacity)
        self.ne = QuadTree((x + hw, y, hw, hh), self.capacity)
        self.sw = QuadTree((x, y + hh, hw, hh), self.capacity)
        self.se = QuadTree((x + hw, y + hh, hw, hh), self.capacity)
        self.divided = True
    # Check if the body is within the boundary of the node        
    def contains(self, body):      
        x, y, w, h = self.boundary
        bx, by = body['pos']
        return x <= bx < x + w and y <= by < y + h
    # Insert a body into the quadtree
    def insert(self, body):
        if not self.contains(body):
            return False
        if len(self.bodies) < self.capacity:
            self.bodies.append(body)
            return True
        if not self.divided:
            self.subdivide()
        return any(qt.insert(body) for qt in [self.nw, self.ne, self.sw, self.se])
    # Query bodies within a given range    
    def query(self, r):
        found = []
        if not self.intersects(r):
            return found
        found.extend([b for b in self.bodies if r[0] <= b['pos'][0] < r[0] + r[2] and r[1] <= b['pos'][1] < r[1] + r[3]])
        if self.divided:
            for qt in [self.nw, self.ne, self.sw, self.se]:
                found.extend(qt.query(r))
        return found
    # Check if the range intersects with the boundary of the node        
    def intersects(self, r):        
        x, y, w, h = self.boundary
        rx, ry, rw, rh = r
        return not (rx > x + w or rx + rw < x or ry > y + h or ry + rh < y)
    # Draw the quadtree boundaries       
    def draw(self, screen, camera_offset=np.array([0.0, 0.0]), zoom=1.0):
        x, y, w, h = self.boundary
        top_left = ((np.array([x, y]) - camera_offset) * zoom).astype(int)
        size = (np.array([w, h]) * zoom).astype(int)
        pygame.draw.rect(screen, (0, 0, 0), (*top_left, *size), 1)
        if self.divided:
            for qt in [self.nw, self.ne, self.sw, self.se]:
                qt.draw(screen, camera_offset, zoom)
    # Clear the quadtree for reuse
    def clear(self):
        self.bodies = []
        if self.divided:
            self.nw.clear()
            self.ne.clear()
            self.sw.clear()
            self.se.clear()
            self.nw = None
            self.ne = None
            self.sw = None
            self.se = None
            self.divided = False
    # Compute force on a body using Barnes-Hut approximation
    def compute_force(self, body, G, theta):
        force = np.zeros(2)
        if not self.bodies and not self.divided:
            return force

        dx = self.center_of_mass[0] - body['pos'][0]
        dy = self.center_of_mass[1] - body['pos'][1]
        dist = np.sqrt(dx**2 + dy**2) + 1e-5  # Softening to avoid singularity
        width = self.boundary[2]

        if (not self.divided and self.bodies and self.bodies[0]['index'] != body['index']) or (width / dist < theta):
            if self.total_mass > 0 and body['index'] != self.bodies[0]['index']:
                force_mag = G * self.total_mass / dist**2
                force += force_mag * np.array([dx, dy]) / dist
        elif self.divided:
            for qt in [self.nw, self.ne, self.sw, self.se]:
                force += qt.compute_force(body, G, theta)
        return force
