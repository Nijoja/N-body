import pygame
import numpy as np
from Body import Body
from quadtree import QuadTree
from Mechanics import compute_orbital_motion
from Camera import camera_offset, zoom, zoom_speed, pan_speed, world_to_screen, update_camera_to_track_body, render_scene
from Utilities import generate_solar_system, detect_collisions, merge_bodies, handle_input, handle_collisions, G, WIDTH, HEIGHT, BLACK, dt

bodies = generate_solar_system()
pygame.init()
font = pygame.font.SysFont("Arial", 18)
screen = pygame.display.set_mode((WIDTH, HEIGHT))
clock, trail, running, step = pygame.time.Clock(), [], True, 0
tracked_body_index = 0
collision_tracker = {}
merge_delay_steps = 60

while running:
    running, camera_offset, zoom, tracked_body_index = handle_input(camera_offset, zoom, zoom_speed, pan_speed, tracked_body_index, bodies)
    if tracked_body_index is not None:
        new_offset = update_camera_to_track_body(bodies, tracked_body_index, zoom, WIDTH, HEIGHT)
        if new_offset is not None: camera_offset = new_offset
    acc = compute_orbital_motion(bodies, dt, screen, camera_offset, zoom, G)
    qt = QuadTree((camera_offset[0], camera_offset[1], WIDTH / zoom, HEIGHT / zoom), 2)
    [qt.insert(b.to_dict()) for b in bodies]
    collisions = detect_collisions(bodies, qt)
    tracked_body_index = handle_collisions(bodies, collisions, collision_tracker, step, merge_delay_steps, tracked_body_index)
    render_scene(screen, bodies, acc, trail, step, zoom, camera_offset, font, clock, tracked_body_index, qt)
    qt.draw(screen, camera_offset, zoom)
    clock.tick(120)
    step += 1
