import pygame
import numpy as np

camera_offset = np.array([0.0, 0.0])
zoom = 1.0
zoom_speed = 0.1
pan_speed = 20

def world_to_screen(pos, offset, zoom): return ((pos - offset) * zoom).astype(int)

def get_visible_bounds(offset, zoom, w, h): return (*offset, *(np.array([w, h]) / zoom))

def update_camera_to_track_body(bodies, tracked_index, zoom, width, height):
    if tracked_index is None: return None
    tracked = next((b for b in bodies if b.index == tracked_index), None)
    return tracked.position - np.array([width, height]) / (2 * zoom) if tracked else None

def render_scene(screen, bodies, acc, trail, step, zoom, offset, font, clock, tracked_index, qt):
    screen.fill((15, 15, 15))
    qt.draw(screen, camera_offset, zoom)
    for i, b in enumerate(bodies):
        screen_pos = world_to_screen(b.position, offset, zoom)
        if i > 0 and step % 10 == 0:
            if len(trail) >= 100 * len(bodies): trail.pop(0)
            trail.append((b.position.copy(), b.color))
        if np.linalg.norm(acc[i]) > 1:
            pygame.draw.line(screen, (255, 255, 255), screen_pos, world_to_screen(b.position + acc[i] / 200, offset, zoom), 2)
        pygame.draw.circle(screen, b.color, screen_pos, max(1, int(b.radius * zoom)))
        if tracked_index == b.index:
            pygame.draw.circle(screen, (255, 255, 255), screen_pos, int(b.radius * zoom) + 5, 1)
    [pygame.draw.circle(screen, c, world_to_screen(p, offset, zoom), 1) for p, c in trail]
    screen.blit(font.render(f"FPS: {int(clock.get_fps())}", True, (50, 255, 100)), (10, 10))
    pygame.display.flip()
