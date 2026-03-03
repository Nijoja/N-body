import pygame
import numpy as np
from Body import Body

G = 6.67430e-11
WIDTH, HEIGHT = 1400, 1400
BLACK = (15, 15, 15)
SCALE = 1e-9
dt = 0.0001
PLANETS_DATA = [(1.989e30, (255, 255, 0)), (3.285e23, (169, 169, 169)), (4.867e24, (255, 239, 213)),(5.972e24, (0, 128, 0)), (6.390e23, (255, 0, 0)), (1.898e27, (255, 165, 0)),(5.683e26, (210, 180, 140)), (8.681e25, (173, 216, 230)), (1.024e26, (0, 0, 139)),(8.302e27, (128, 0, 128))]

def generate_solar_system():
    bodies = []
    semi_axes = 50 + (np.arange(1, len(PLANETS_DATA)) ** 2 * 5)
    ecc = np.random.rand(len(PLANETS_DATA) - 1) * 0.1
    theta = np.random.rand(len(PLANETS_DATA) - 1) * 2 * np.pi
    x = WIDTH / 2 + semi_axes * (np.cos(theta) - ecc)
    y = HEIGHT / 2 + semi_axes * np.sqrt(1 - ecc**2) * np.sin(theta)
    for i, (m, c) in enumerate(PLANETS_DATA):
        pos = [WIDTH / 2, HEIGHT / 2] if i == 0 else [x[i-1], y[i-1]]
        v = np.sqrt(G * PLANETS_DATA[0][0] * SCALE * (1 + ecc[i-1]) / semi_axes[i-1]) if i > 0 else 0
        vel = [0, 0] if i == 0 else [-v * np.sin(theta[i-1]), v * np.cos(theta[i-1])]
        radius = max(2, int(np.log10(m * SCALE * SCALE) * 1.0 - 1))
        bodies.append(Body(m * SCALE, pos, vel, c, index=i, radius=radius))
    return bodies

def detect_collisions(bodies, qt):
    collisions = []
    for b in bodies:
        r = b.radius * 2
        nearby = qt.query((b.position[0] - r, b.position[1] - r, r * 2, r * 2))
        for other in nearby:
            if other['index'] != b.index and np.linalg.norm(b.position - other['pos']) < (b.radius + other['radius']):
                collisions.append((b.index, other['index']))
    return collisions
    
def handle_collisions(bodies, collisions, tracker, step, delay, tracked_index):
    for i, j in collisions:
        key = (min(i, j), max(i, j))
        if key not in tracker:
            tracker[key] = step
            print(f"Collision detected between body {i} and {j}")
        elif step - tracker[key] >= delay:
            merge_bodies(bodies, i, j)
            if tracked_index in key: tracked_index = min(i, j)
            del tracker[key]
    for key in list(tracker.keys()):
        if key not in [(min(i, j), max(i, j)) for i, j in collisions]: del tracker[key]
    return tracked_index

def merge_bodies(bodies, i, j):
    if bodies[j].mass > bodies[i].mass: i, j = j, i
    b1, b2 = bodies[i], bodies[j]
    m1, m2 = b1.mass, b2.mass
    new_mass = m1 + m2
    new_velocity = (m1 * b1.velocity + m2 * b2.velocity) / new_mass
    new_position = (m1 * b1.position + m2 * b2.position) / new_mass
    new_color = tuple(int((b1.color[k] * m1 + b2.color[k] * m2) / new_mass) for k in range(3))
    new_radius = (b1.radius**3 + b2.radius**3)**(1/3)
    bodies[i] = Body(new_mass, new_position, new_velocity, new_color, index=i, radius=new_radius)
    del bodies[j]
    for idx, b in enumerate(bodies): b.index = idx
    print(f"Bodies {i} and {j} merged into body {i}")

def handle_input(camera_offset, zoom, zoom_speed, pan_speed, tracked_body_index, bodies):
    keys = pygame.key.get_pressed()
    camera_offset += zoom**-1 * pan_speed * np.array([keys[pygame.K_RIGHT] - keys[pygame.K_LEFT], keys[pygame.K_DOWN] - keys[pygame.K_UP]])

    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            return False, camera_offset, zoom, tracked_body_index
        elif event.type == pygame.MOUSEWHEEL:
            zoom *= 1 + zoom_speed * event.y
            zoom = max(0.01, min(zoom, 100))
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            mouse_pos = np.array(pygame.mouse.get_pos())
            world_pos = mouse_pos / zoom + camera_offset
            for b in bodies:
                if np.linalg.norm(world_pos - b.position) < b.radius:
                    tracked_body_index = b.index
                    break
            else:
                tracked_body_index = None
    return True, camera_offset, zoom, tracked_body_index


