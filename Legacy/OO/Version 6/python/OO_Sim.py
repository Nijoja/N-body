import pygame, quadtree, Mechanics, Camera, Utilities, Collision, numpy as np

pygame.init()
font = pygame.font.SysFont("Arial", 18)
screen = pygame.display.set_mode((Utilities.WIDTH, Utilities.HEIGHT))
clock = pygame.time.Clock()

def menu(screen, font):
    opt1, opt2 = pygame.Rect(0, 0, 420, 70), pygame.Rect(0, 0, 420, 70)
    opt1.center, opt2.center = (Utilities.WIDTH//2, Utilities.HEIGHT//2 - 60), (Utilities.WIDTH//2, Utilities.HEIGHT//2 + 40)
    while True:
        for e in pygame.event.get():
            if e.type == pygame.QUIT: pygame.quit(); raise SystemExit
        for e in pygame.event.get(): pass
        pressed = pygame.key.get_pressed()
        if pressed[pygame.K_1]: return 1
        if pressed[pygame.K_2]: return 2
        screen.fill((20, 20, 20))
        t1 = font.render("1) Solar System", True, (240, 240, 240))
        t2 = font.render("2) N-Body", True, (240, 240, 240))
        pygame.draw.rect(screen, (60, 60, 60), opt1, border_radius=8)
        pygame.draw.rect(screen, (60, 60, 60), opt2, border_radius=8)
        screen.blit(t1, t1.get_rect(center=opt1.center))
        screen.blit(t2, t2.get_rect(center=opt2.center))
        pygame.display.flip(); clock.tick(60)
def center_camera_to_bodies(bodies, margin=0.1):
    p = np.array([b.position for b in bodies])
    mn, mx = p.min(0), p.max(0)
    center = (mn + mx) / 2; size = np.maximum(mx - mn, 1)
    w, h = Utilities.WIDTH, Utilities.HEIGHT
    zx = (1 - margin) * w / size[0]; zy = (1 - margin) * h / size[1]
    Camera.zoom = max(0.05, min(zx, zy, 5.0))
    Camera.camera_offset = center - np.array([w, h]) / Camera.zoom / 2
while True:
    mode = menu(screen, font)
    trail, step = [], 0
    tracked_body_index, collision_tracker = None, {}
    if mode == 1:
        Utilities.radius_mode = 'solar'
        bodies = Utilities.generate_solar_system()
        merge_delay_steps = 45
        draw_trail = True
        draw_vectors = True
        Utilities.dt = 1e-4
        render_skip = 1; draw_tree = False
    else:
        Utilities.radius_mode = 'generic'
        bodies = Utilities.generate_mass_cloud(600, (1e23, 1e27), 5000, (Utilities.WIDTH , Utilities.HEIGHT ))
        merge_delay_steps = 1
        draw_trail = False
        draw_vectors = False
        Utilities.dt = 1e-4
        render_skip = 1; draw_tree = False
        center_camera_to_bodies(bodies)
    running = True
    while running:
        running, Camera.camera_offset, Camera.zoom, tracked_body_index, draw_tree, draw_vectors, draw_trail, go_menu = Utilities.handle_input(
            Camera.camera_offset, Camera.zoom, Camera.zoom_speed, Camera.pan_speed, tracked_body_index, bodies, draw_tree, draw_vectors, draw_trail
        )
        if go_menu: break
        Camera.camera_offset = Camera.update_camera(bodies, tracked_body_index, Camera.zoom, Utilities.WIDTH, Utilities.HEIGHT, Camera.camera_offset)
        qt = quadtree.QuadTree((Camera.camera_offset[0], Camera.camera_offset[1], Utilities.WIDTH / Camera.zoom, Utilities.HEIGHT / Camera.zoom), 1)
        for b in bodies: qt.insert(b.to_dict())
        acc = Mechanics.compute_orbital_motion(bodies, Utilities.dt, screen, Camera.camera_offset, Camera.zoom, Utilities.G, qt, mode)
        if mode == 1:
            collisions = Collision.detect_collisions(bodies, qt)
        else:
            cell = max(16, 8 * max(b.radius for b in bodies))
            collisions = Collision.detect_collisions_grid(bodies, cell)
        tracked_body_index = Collision.handle_collisions(bodies, collisions, collision_tracker, step, merge_delay_steps, tracked_body_index)
        if step % render_skip == 0:
            Camera.render_scene(screen, bodies, acc, trail, step, Camera.zoom, Camera.camera_offset, font, clock, tracked_body_index, qt, draw_trail, draw_vectors, draw_tree, hud_hz=4)
        clock.tick(255); step += 1
    if not running: break