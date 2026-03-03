import pygame, numpy as np
from Body import Body
G = 6.67430e-11
WIDTH, HEIGHT = 2000, 1400
BLACK = (15, 15, 15)
SCALE = 1e-9
dt = 0.0001
theta = 5.0
radius_mode = 'solar'
ALPHA_SOLAR, BETA_SOLAR, MIN_SOLAR, MAX_SOLAR = 2, 12.5, 2, 25
ALPHA_GENERIC, BETA_GENERIC, MIN_GENERIC, MAX_GENERIC = 2, 15, 1.5, 10
def mass_to_radius(m):
    if m <= 0: return 1
    lg = float(np.log10(m))
    r = int(ALPHA_SOLAR * (lg - BETA_SOLAR)) if radius_mode == 'solar' else int(ALPHA_GENERIC * (lg - BETA_GENERIC))
    return max((MIN_SOLAR, MIN_GENERIC)[radius_mode == 'generic'], min((MAX_SOLAR, MAX_GENERIC)[radius_mode == 'generic'], r))
PLANETS_DATA = [(1.989e30, (255, 255, 0)),(3.285e23, (169, 169, 169)),(4.867e24, (255, 239, 213)),(5.972e24, (0, 128, 0)),(6.390e23, (255, 0, 0)),(1.898e27, (255, 165, 0)),(5.683e26, (210, 180, 140)),(8.681e25, (173, 216, 230)),(1.024e26, (0, 0, 180)),(8.302e27, (128, 0, 128))]
def generate_solar_system():
    bodies = []
    semi_axes = 50 + (np.arange(1, len(PLANETS_DATA))**2 * 5)
    ecc = np.random.rand(len(PLANETS_DATA) - 1) * 0.1
    theta = np.random.rand(len(PLANETS_DATA) - 1) * 2 * np.pi
    x = WIDTH/2 + semi_axes * (np.cos(theta) - ecc)
    y = HEIGHT/2 + semi_axes * np.sqrt(1 - ecc**2) * np.sin(theta)
    for i, (m, c) in enumerate(PLANETS_DATA):
        pos = [WIDTH/2, HEIGHT/2] if i == 0 else [x[i-1], y[i-1]]
        v = np.sqrt(G * PLANETS_DATA[0][0] * SCALE * (1 + ecc[i-1]) / semi_axes[i-1]) if i > 0 else 0
        vel = [0, 0] if i == 0 else [-v * np.sin(theta[i-1]), v * np.cos(theta[i-1])]
        ms = m * SCALE
        bodies.append(Body(ms, pos, vel, c, index=i, radius=mass_to_radius(ms)))
    return bodies
def _rand_unit_vec():
    a = np.random.rand() * 2 * np.pi; return np.array([np.cos(a), np.sin(a)], dtype=float)
def generate_mass_cloud(count, mass_range, velocity_magnitude, area_bounds=(1, 1), seed=None):
    if seed is not None: np.random.seed(seed)
    w, h = area_bounds; radius = np.sqrt(w * h / np.pi); bodies = []
    for i in range(count):
        mass = mass_range[0] + (mass_range[1]-mass_range[0]) * np.random.beta(0.01, 10.0); r = np.sqrt(np.random.uniform(0, 1)) * radius; theta = np.random.uniform(0, 2 * np.pi)
        pos = np.array([r * np.cos(theta), r * np.sin(theta)], dtype=float); ms = mass * SCALE; color = tuple(np.random.randint(50, 255) for _ in range(3))
        if velocity_magnitude > 0:
            n = np.linalg.norm(pos); t = (np.array([-pos[1], pos[0]], dtype=float) / n) if n > 1e-9 else _rand_unit_vec(); vel = (np.random.rand() * velocity_magnitude) * t
        else:
            vel = 5.0 * _rand_unit_vec() * np.random.rand()
        bodies.append(Body(ms, pos, vel, color, index=i, radius=mass_to_radius(ms)))
    return bodies
def handle_input(camera_offset, zoom, zoom_speed, pan_speed, tracked_body_index, bodies, draw_tree, draw_vectors, draw_trail):
    keys = pygame.key.get_pressed()
    camera_offset += zoom**-1 * pan_speed * np.array([keys[pygame.K_RIGHT] - keys[pygame.K_LEFT], keys[pygame.K_DOWN] - keys[pygame.K_UP]])
    go_menu = False
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            return False, camera_offset, zoom, tracked_body_index, draw_tree, draw_vectors, draw_trail, go_menu
        elif event.type == pygame.MOUSEWHEEL:
            zoom *= 1 + zoom_speed * event.y
            zoom = max(0.01, min(zoom, 100))
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            mp = np.array(pygame.mouse.get_pos()); wp = mp / zoom + camera_offset
            for b in bodies:
                if np.linalg.norm(wp - b.position) < b.radius: tracked_body_index = b.index; break
            else: tracked_body_index = None
        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_q: draw_tree = not draw_tree
            elif event.key == pygame.K_v: draw_vectors = not draw_vectors
            elif event.key == pygame.K_t: draw_trail = not draw_trail
            elif event.key == pygame.K_m: go_menu = True
            elif event.key in (pygame.K_EQUALS, pygame.K_PLUS, pygame.K_KP_PLUS):
                globals()['dt'] = min(dt * 2.0, 1.0)
            elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                globals()['dt'] = max(dt / 2.0, 1e-8)
            elif event.key == pygame.K_COMMA and (event.mod & pygame.KMOD_SHIFT):
                globals()['theta'] = max(theta / 2.0, 0.1)
            elif event.key == pygame.K_PERIOD and (event.mod & pygame.KMOD_SHIFT):
                globals()['theta'] = min(theta * 2.0, 20.0) 
    return True, camera_offset, zoom, tracked_body_index, draw_tree, draw_vectors, draw_trail, go_menu