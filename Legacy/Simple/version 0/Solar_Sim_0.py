import pygame
import numpy as np

G, WIDTH, HEIGHT, BLACK, SCALE = 6.67430e-11, 900, 900, (0, 0, 0), 1e-9
COLORS = {"sun": (255, 255, 0), "mercury": (169, 169, 169), "venus": (255, 239, 213), "earth": (0, 128, 0), "mars": (255, 0, 0), "jupiter": (255, 165, 0), "saturn": (210, 180, 140), "uranus": (173, 216, 230), "neptune": (0, 0, 139)}
c = 3e8  # Speed of light in m/s

def generate_solar_system():
    positions, velocities, masses = np.array([[WIDTH / 2, HEIGHT / 2]]), np.array([[0, 0]]), np.array([1.989e30 * SCALE])
    planet_data = [(3.285e23, COLORS["mercury"]), (4.867e24, COLORS["venus"]), (5.972e24, COLORS["earth"]), (6.39e23, COLORS["mars"]), (1.898e27, COLORS["jupiter"]), (5.683e26, COLORS["saturn"]), (8.681e25, COLORS["uranus"]), (1.024e26, COLORS["neptune"])]
    for i, (mass, color) in enumerate(planet_data):
        r, theta = 50 * (i + 1), np.random.rand() * 2 * np.pi
        x, y = WIDTH / 2 + r * np.cos(theta), HEIGHT / 2 + r * np.sin(theta)
        v = np.sqrt(G * masses[0] / r)
        positions, velocities, masses = np.vstack([positions, [x, y]]), np.vstack([velocities, [-v * np.sin(theta), v * np.cos(theta)]]), np.append(masses, mass * SCALE)
    return positions, velocities, masses, [COLORS["sun"]] + [color for _, color in planet_data]

def update_particles(positions, velocities, masses, dt):
    r = positions[:, np.newaxis] - positions
    distances = np.linalg.norm(r, axis=2)
    np.fill_diagonal(distances, np.inf)
    forces = np.sum((-G * masses[:, np.newaxis] * masses / distances**2)[:, :, np.newaxis] * (r / distances[:, :, np.newaxis]), axis=1)
    
    speeds = np.linalg.norm(velocities, axis=1)
    lorentz_factors = 1 / np.sqrt(1 - (speeds / c)**2)
    relativistic_masses = masses * lorentz_factors
    
    velocities += (forces / relativistic_masses[:, np.newaxis]) * dt
    positions += velocities * dt

positions, velocities, masses, colors = generate_solar_system()
dt = 0.0001

pygame.init()
screen = pygame.display.set_mode((WIDTH, HEIGHT))
clock = pygame.time.Clock()
trail_draw_interval = 5
trail_positions = {i: [] for i in range(1, len(positions))}
clear_interval = 500  # Maximum trail length (roughly corresponds to 2 Neptune years)
step_counter = 0

running = True
while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
    screen.fill(BLACK)
    update_particles(positions, velocities, masses, dt)
    for i, pos in enumerate(positions):
        if np.isnan(pos).any() or not (0 <= pos[0] < WIDTH and 0 <= pos[1] < HEIGHT):
            continue 
        if i > 0:
            if step_counter % trail_draw_interval == 0:
                if len(trail_positions[i]) < clear_interval:
                    trail_positions[i].append(pos.copy())
                else:
                    trail_positions[i].pop(0)  # Remove the oldest trail position
                    trail_positions[i].append(pos.copy())
        pygame.draw.circle(screen, colors[i], pos.astype(int), int(np.log(masses[i] * SCALE)))   
    for i in trail_positions:
        for trail_pos in trail_positions[i]:
            pygame.draw.circle(screen, colors[i], trail_pos.astype(int), 1)   
    pygame.display.flip()
    clock.tick(60)
    step_counter += 1
pygame.quit()