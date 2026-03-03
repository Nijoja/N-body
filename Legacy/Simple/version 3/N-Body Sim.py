#N. Jacobson, 1.00.06
import pygame
import numpy as np
from quadtree import QuadTree

G = 6.67430e-11
WIDTH = HEIGHT = 1400
BLACK = (15, 15, 15)
SCALE = 1e-9
dt = 0.0001
PLANETS_DATA = [(1.989e30, (255, 255, 0)), (3.285e23, (169, 169, 169)), (4.867e24, (255, 239, 213)),(5.972e24, (0, 128, 0)), (6.390e23, (255, 0, 0)), (1.898e27, (255, 165, 0)),(5.683e26, (210, 180, 140)), (8.681e25, (173, 216, 230)), (1.024e26, (0, 0, 139)),(8.302e27, (128, 0, 128))]
camera_offset = np.array([0.0, 0.0])
zoom = 1.0
zoom_speed = 0.1
pan_speed = 20
#Camera Code
def world_to_screen(pos, offset, zoom):
    return ((pos - offset) * zoom).astype(int)
#Returns the visible world-space bounds of the screen based on camera offset and zoom
def get_visible_bounds(offset, zoom, width, height):
    size = np.array([width, height]) / zoom
    return (*offset, *size)
#Function works double, computes the total acc on an object (sun_inc = TRUE), and also excludes the sun for planetary force vector visualization (sun_inc = FALSE)
def compute_accelerations(pos, masses, qt, sun_included, G):
    acc = np.zeros_like(pos)
    for i, p in enumerate(pos):
        bodies = qt.query(qt.boundary)
        indices = [b['index'] for b in bodies if b['index'] != i and (sun_included or b['index'] != 0)]
        if indices:
            r_ij = pos[i] - pos[indices]
            r2 = np.sum(r_ij**2, axis=1, keepdims=True)
            r_norm = np.sqrt(r2)
            force = -G * masses[indices, None] * r_ij / (r_norm**3 + 1e-10) #Softening to avoid singularity
            acc[i] += np.sum(force, axis=0)
    return acc
#Stepwise Fourth-order Runge-Kutta method
def rk4(pos, vel, masses, dt, G, offset, zoom):
    def step(p, v):
        bounds = get_visible_bounds(offset, zoom, WIDTH, HEIGHT)
        qt = QuadTree(bounds, 3)
        for i in range(len(masses)):
            qt.insert({'pos': p[i], 'mass': masses[i], 'index': i})
        a = compute_accelerations(p, masses, qt, True, G)
        return a * dt, v * dt
    k = []
    for i in range(4):
        p = pos + (0.5 if i in [1, 2] else 1 if i == 3 else 0) * (k[i-1][1] if i else 0)
        v = vel + (0.5 if i in [1, 2] else 1 if i == 3 else 0) * (k[i-1][0] if i else 0)
        k.append(step(p, v))
    vel += (k[0][0] + 2*k[1][0] + 2*k[2][0] + k[3][0]) / 6
    pos += (k[0][1] + 2*k[1][1] + 2*k[2][1] + k[3][1]) / 6
    return pos, vel
#Uses rk4 and compute_acc to drive the simulation
def compute_orbital_motion(pos, vel, masses, dt, screen, offset, zoom, G):
    bounds = get_visible_bounds(offset, zoom, WIDTH, HEIGHT)
    qt = QuadTree(bounds, 2)
    for i in range(len(masses)):
        qt.insert({'pos': pos[i], 'mass': masses[i], 'index': i})
    pos, vel = rk4(pos, vel, masses, dt, G, offset, zoom)
    qt.clear()
    for i in range(len(masses)):
        qt.insert({'pos': pos[i], 'mass': masses[i], 'index': i})
    acc = compute_accelerations(pos, masses, qt, False, G)
    qt.draw(screen, offset, zoom)
    return pos, vel, acc
#Initializes planets at random locations in their orbit, then calculates an eccentricity and required initial velocity for that orbit.
def generate_solar_system():
    pos = [[WIDTH / 2, HEIGHT / 2]]
    vel = [[0, 0]]
    masses = [PLANETS_DATA[0][0] * SCALE]
    semi_axes = 50 + (np.arange(1, len(PLANETS_DATA)) ** 2 * 5)
    ecc = np.random.rand(len(PLANETS_DATA) - 1) * 0.1
    theta = np.random.rand(len(PLANETS_DATA) - 1) * 2 * np.pi
    x = WIDTH / 2 + semi_axes * (np.cos(theta) - ecc)
    y = HEIGHT / 2 + semi_axes * np.sqrt(1 - ecc**2) * np.sin(theta)
    v = np.sqrt(G * masses[0] * (1 + ecc) / semi_axes)
    pos += list(np.column_stack((x, y)))
    vel += list(np.column_stack((-v * np.sin(theta), v * np.cos(theta))))
    masses += [m * SCALE for m, _ in PLANETS_DATA[1:]]
    return np.array(pos), np.array(vel), np.array(masses), [c for _, c in PLANETS_DATA]

positions, velocities, masses, colors = generate_solar_system()
pygame.init()
font = pygame.font.SysFont("Arial", 18)
screen = pygame.display.set_mode((WIDTH, HEIGHT))
clock = pygame.time.Clock()
trail = []
running = True
step = 0

while running:
    keys = pygame.key.get_pressed()
    if keys[pygame.K_LEFT]: camera_offset[0] -= pan_speed / zoom
    if keys[pygame.K_RIGHT]: camera_offset[0] += pan_speed / zoom
    if keys[pygame.K_UP]: camera_offset[1] -= pan_speed / zoom
    if keys[pygame.K_DOWN]: camera_offset[1] += pan_speed / zoom
    for event in pygame.event.get(): #I don't know why this for() is here. If I remove it there is a crash
        if event.type == pygame.QUIT:
            running = False
        elif event.type == pygame.MOUSEWHEEL:
            zoom *= 1 + zoom_speed * event.y
            zoom = max(0.01, min(zoom, 100)) #Clamp zoom to avoid extreme values
    screen.fill(BLACK)
    positions, velocities, acc = compute_orbital_motion(positions, velocities, masses, dt, screen, camera_offset, zoom, G)
    for i, pos in enumerate(positions):
        screen_pos = world_to_screen(pos, camera_offset, zoom)
        if i > 0 and step % 10 == 0:
            if len(trail) >= 100 * len(masses): trail.pop(0)
            trail.append((pos.copy(), colors[i]))
        if np.linalg.norm(acc[i]) > 1:
            pygame.draw.line(screen, (255, 255, 255), screen_pos, world_to_screen(pos + acc[i] / 200, camera_offset, zoom), 2)
        pygame.draw.circle(screen, colors[i], screen_pos, max(1, int(np.log10(masses[i] * SCALE) * zoom)))
    for p, c in trail:
        pygame.draw.circle(screen, c, world_to_screen(p, camera_offset, zoom), 1)
    fps = font.render(f"FPS: {int(clock.get_fps())}", True, (50, 255, 100))
    screen.blit(fps, (10, 10))
    pygame.display.flip()
    clock.tick(300)
    step += 1

pygame.quit()
