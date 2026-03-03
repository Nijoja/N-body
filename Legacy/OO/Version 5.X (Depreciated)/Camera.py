import pygame, numpy as np
camera_offset = np.array([0.0, 0.0]); zoom = 1.0; zoom_speed = 0.1; pan_speed = 20
_last_hud_ms = 0; _fps_surf = None; _bod_surf = None; _dt_surf = None; _theta_surf = None
def world_to_screen(pos, offset, zoom): return (pos - offset) * zoom
def screen_to_world(pos, offset, zoom): return pos / zoom + offset
def get_visible_bounds(offset, zoom, w, h): return (*offset, *(np.array([w, h]) / zoom))
def update_camera_to_track_body(bodies, tracked_index, zoom, width, height):
    tracked = next((b for b in bodies if b.index == tracked_index), None); return tracked.position - (np.array([width/2, height/2]) / zoom)
def update_camera(bodies, tracked_body_index, zoom, width, height, camera_offset):
    if tracked_body_index is not None: camera_offset = update_camera_to_track_body(bodies, tracked_body_index, zoom, width, height)
    return camera_offset
def render_scene(screen, bodies, acc, trail, step, zoom, offset, font, clock, tracked_index, qt, draw_trail, draw_vectors, draw_tree=False, hud_hz=4):
    import Utilities
    screen.fill((25, 25, 25))
    if draw_tree: qt.draw(screen, offset, zoom)
    w, h = screen.get_size(); bound = 2 * max(w, h)
    for i, b in enumerate(bodies):
        spv = world_to_screen(b.position, offset, zoom); sp = (int(spv[0]), int(spv[1]))
        if sp[0] < -bound or sp[0] > bound or sp[1] < -bound or sp[1] > bound: continue
        if draw_trail and i > 0 and step % 20 == 0:
            if len(trail) >= 10 * len(bodies): trail.pop(0)
            trail.append((b.position.copy(), b.color))
        if draw_vectors:
            a = float(np.linalg.norm(acc[i]))
            if a > 7500:
                epv = world_to_screen(b.position + acc[i] / 255, offset, zoom); ep = (int(epv[0]), int(epv[1]))
                pygame.draw.line(screen, (200, 200, 200), sp, ep, 2)
        r = max(1, int(b.radius * zoom))
        pygame.draw.circle(screen, b.color, sp, r)
        if tracked_index == b.index: pygame.draw.circle(screen, (255, 255, 255), sp, r + 5, 1)
    if draw_trail:
        for p, c in trail:
            tpv = world_to_screen(p, offset, zoom); tp = (int(tpv[0]), int(tpv[1]))
            if -bound <= tp[0] <= bound and -bound <= tp[1] <= bound: pygame.draw.circle(screen, c, tp, 1)
    global _last_hud_ms, _fps_surf, _bod_surf, _dt_surf, _theta_surf
    now = pygame.time.get_ticks()
    if _fps_surf is None or now - _last_hud_ms > int(1000 / hud_hz):
        _fps_surf = font.render(f"FPS: {int(clock.get_fps())}", True, (50, 255, 100)); _bod_surf = font.render(f"Bodies: {len(bodies)}", True, (100, 200, 255)); _dt_surf = font.render(f"dt: {Utilities.dt:.2e}", True, (255, 200, 100)); _theta_surf = font.render(f"theta: {Utilities.theta:.2f}", True, (255, 150, 150)); _last_hud_ms = now
    screen.blit(_fps_surf, (10, 10)); screen.blit(_bod_surf, (10, 35)); screen.blit(_dt_surf, (10, 60)); screen.blit(_theta_surf, (10, 85))
    pygame.display.flip()