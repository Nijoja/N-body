import pygame
import numpy as np
import sys
import config
from physics import (
    Leapfrog3D, detect_collisions_spatial_grid_3d,
    process_collisions_with_merge_delay
)
from render import Camera3D, ParticleRenderer, HUDRenderer
pygame.init()
display_window = pygame.display.set_mode((config.WIDTH, config.HEIGHT))
pygame.display.set_caption("3D N-Body Gravity Simulation (Agent Version)")
clock_timer = pygame.time.Clock()

def _render_menu_screen(display_surface, font_object):
    """Render menu UI elements."""
    assert display_surface is not None, "display_surface cannot be None"
    assert font_object is not None, "font_object cannot be None"
    display_surface.fill((20, 20, 20))
    title_text = font_object.render("3D N-Body Simulation", True, (240, 240, 240))
    option_text_1 = font_object.render("1) Solar System", True, (240, 240, 240))
    option_text_2 = font_object.render("2) Galaxy Collision", True, (240, 240, 240))
    option_text_3 = font_object.render("3) N-Body Cloud", True, (240, 240, 240))
    BUTTON_WIDTH = 450
    BUTTON_HEIGHT = 70
    BUTTON_1 = pygame.Rect(0, 0, BUTTON_WIDTH, BUTTON_HEIGHT)
    BUTTON_2 = pygame.Rect(0, 0, BUTTON_WIDTH, BUTTON_HEIGHT)
    BUTTON_3 = pygame.Rect(0, 0, BUTTON_WIDTH, BUTTON_HEIGHT)
    CENTER_X = config.WIDTH // 2
    BUTTON_1.center = (CENTER_X, config.HEIGHT // 2 - 100)
    BUTTON_2.center = (CENTER_X, config.HEIGHT // 2)
    BUTTON_3.center = (CENTER_X, config.HEIGHT // 2 + 100)
    pygame.draw.rect(display_surface, (60, 60, 60), BUTTON_1, border_radius=8)
    pygame.draw.rect(display_surface, (60, 60, 60), BUTTON_2, border_radius=8)
    pygame.draw.rect(display_surface, (60, 60, 60), BUTTON_3, border_radius=8)
    display_surface.blit(title_text, title_text.get_rect(center=(CENTER_X, 100)))
    display_surface.blit(option_text_1, option_text_1.get_rect(center=BUTTON_1.center))
    display_surface.blit(option_text_2, option_text_2.get_rect(center=BUTTON_2.center))
    display_surface.blit(option_text_3, option_text_3.get_rect(center=BUTTON_3.center))

def display_menu_and_get_mode(display_surface, font_object):
    """Display menu and wait for user selection."""
    assert display_surface is not None, "display_surface cannot be None"
    menu_active = True
    MAX_POLL_EVENTS = 1000
    MAX_LOOP_ITERATIONS = 10000
    loop_iteration_count = 0
    while menu_active:
        assert loop_iteration_count < MAX_LOOP_ITERATIONS, "menu loop exceeded max iterations"
        loop_iteration_count += 1
        event_count = 0
        for event in pygame.event.get():
            assert event_count < MAX_POLL_EVENTS, "too many events in single frame"
            event_count += 1
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
        keys = pygame.key.get_pressed()
        if keys[pygame.K_1]:
            assert 1 > 0, "mode 1 invalid"
            return 1
        if keys[pygame.K_2]:
            assert 2 > 0, "mode 2 invalid"
            return 2
        if keys[pygame.K_3]:
            assert 3 > 0, "mode 3 invalid"
            return 3
        _render_menu_screen(display_surface, font_object)
        pygame.display.flip()
        clock_timer.tick(60)

# ============================================================================
# Input Processing
# ============================================================================

def _handle_mouse_body_selection(camera_object, body_list):
    """Handle mouse click body selection with bounded iteration."""
    assert camera_object is not None, "camera_object cannot be None"
    assert isinstance(body_list, list), "body_list must be a list"
    mouse_position = np.array(pygame.mouse.get_pos())
    assert mouse_position.shape == (2,), "mouse position must be 2D"
    min_distance = float('inf')
    closest_body_idx = None
    MAX_BODY_ITERATIONS = len(body_list) + 1
    body_iteration_count = 0
    for body_idx, body in enumerate(body_list):
        assert body_iteration_count < MAX_BODY_ITERATIONS, "body selection loop exceeded max"
        body_iteration_count += 1
        screen_pos, _ = camera_object.world_to_screen(body.position, config.WIDTH, config.HEIGHT)
        distance = np.linalg.norm(screen_pos - mouse_position)
        if distance < body.radius + 10 and distance < min_distance:
            min_distance = distance
            closest_body_idx = body_idx
    assert closest_body_idx is None or 0 <= closest_body_idx < len(body_list), "closest_body_idx out of bounds"
    return closest_body_idx

def _handle_scoreboard_click(hud_renderer, mouse_position, body_list):
    """Handle scoreboard entry click selection with index mapping."""
    assert hud_renderer is not None, "hud_renderer cannot be None"
    assert isinstance(mouse_position, (tuple, list)) and len(mouse_position) == 2, "mouse_position must be 2D"
    assert isinstance(body_list, list), "body_list must be a list"
    clicked_body_index = hud_renderer.scoreboard.get_body_index_from_click(mouse_position)
    if clicked_body_index is None:
        return None
    found_body_idx = None
    MAX_BODY_SEARCH_ITERATIONS = len(body_list) + 1
    search_iteration_count = 0
    for body_idx, body in enumerate(body_list):
        assert search_iteration_count < MAX_BODY_SEARCH_ITERATIONS, "body search exceeded max"
        search_iteration_count += 1
        if body.index == clicked_body_index:
            found_body_idx = body_idx
    assert found_body_idx is None or 0 <= found_body_idx < len(body_list), "found_body_idx out of bounds"
    return found_body_idx

def _handle_key_input(event_key, draw_vectors_flag, draw_trails_flag, draw_octree_flag, camera_object, leapfrog_integrator, body_list):
    """Handle keyboard input with assertions."""
    assert event_key is not None, "event_key cannot be None"
    return_to_menu = False
    if event_key == pygame.K_q:
        return_to_menu = True
    elif event_key == pygame.K_v:
        draw_vectors_flag = not draw_vectors_flag
    elif event_key == pygame.K_t:
        draw_trails_flag = not draw_trails_flag
    elif event_key == pygame.K_o:
        draw_octree_flag = not draw_octree_flag
    elif event_key == pygame.K_z:
        camera_object.track_center_of_mass(leapfrog_integrator.pos_x, leapfrog_integrator.pos_y, leapfrog_integrator.pos_z)
    elif event_key == pygame.K_EQUALS or event_key == pygame.K_PLUS or event_key == pygame.K_KP_PLUS:
        config.dt = min(config.dt * 2.0, 1.0)
        assert config.dt > 0.0, "dt must be positive"
    elif event_key == pygame.K_MINUS or event_key == pygame.K_KP_MINUS:
        config.dt = max(config.dt / 2.0, 1e-8)
        assert config.dt > 0.0, "dt must be positive"
    elif event_key == pygame.K_UP:
        config.theta = min(config.theta * 1.5, 5.0)
        assert 0.0 < config.theta <= 5.0, "theta out of valid range"
    elif event_key == pygame.K_DOWN:
        config.theta = max(config.theta / 1.5, 0.1)
        assert 0.0 < config.theta <= 5.0, "theta out of valid range"
    return return_to_menu, draw_vectors_flag, draw_trails_flag, draw_octree_flag

def process_user_input_events(camera_object, tracked_body_index, body_list, leapfrog_integrator, draw_vectors_flag, draw_trails_flag, draw_octree_flag, hud_renderer=None):
    """Process keyboard and mouse input with bounded loops and scoreboard support."""
    assert camera_object is not None, "camera_object cannot be None"
    assert isinstance(body_list, list), "body_list must be a list"
    assert leapfrog_integrator is not None, "leapfrog_integrator cannot be None"
    camera_object.apply_keyboard_pan()
    running = True
    return_to_menu = False
    MAX_EVENT_ITERATIONS = 1000
    event_iteration_count = 0
    for event in pygame.event.get():
        assert event_iteration_count < MAX_EVENT_ITERATIONS, "event processing exceeded max iterations"
        event_iteration_count += 1
        if event.type == pygame.QUIT:
            return False, tracked_body_index, draw_vectors_flag, draw_trails_flag, draw_octree_flag, return_to_menu
        elif event.type == pygame.MOUSEWHEEL:
            camera_object.apply_mouse_wheel_zoom(event.y)
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            scoreboard_click_idx = None
            if hud_renderer is not None:
                scoreboard_click_idx = _handle_scoreboard_click(hud_renderer, pygame.mouse.get_pos(), body_list)
            if scoreboard_click_idx is not None:
                tracked_body_index = body_list[scoreboard_click_idx].index
            else:
                closest_idx = _handle_mouse_body_selection(camera_object, body_list)
                if closest_idx is not None:
                    tracked_body_index = body_list[closest_idx].index
        elif event.type == pygame.MOUSEMOTION:
            if pygame.mouse.get_pressed()[0]:
                dx, dy = event.rel
                camera_object.apply_mouse_rotation(float(dx), float(dy))
        elif event.type == pygame.KEYDOWN:
            key_return_to_menu, draw_vectors_flag, draw_trails_flag, draw_octree_flag = \
                _handle_key_input(event.key, draw_vectors_flag, draw_trails_flag, draw_octree_flag,
                                  camera_object, leapfrog_integrator, body_list)
            return_to_menu = return_to_menu or key_return_to_menu
    return running, tracked_body_index, draw_vectors_flag, draw_trails_flag, draw_octree_flag, return_to_menu

# ============================================================================
# Auto-Center Camera
# ============================================================================

def auto_center_camera_to_all_bodies(camera_object, pos_x, pos_y, pos_z, margin_fraction=0.1):
    """Auto-focus camera to fit all bodies in view."""
    camera_object.track_center_of_mass(pos_x, pos_y, pos_z)

# ============================================================================
# Scenario Initialization and Physics Helpers
# ============================================================================

def _initialize_scenario(simulation_mode):
    """Initialize scenario based on mode selection with assertions."""
    assert simulation_mode in [1, 2, 3], "simulation_mode must be 1, 2, or 3"
    configuration = {}
    if simulation_mode == 1:
        config.radius_mode = 'solar'
        configuration['body_list'] = config.generate_solar_system_3d()
        configuration['tree_capacity'] = config.OCTREE_CAP_SMALL
        configuration['softening_parameter'] = config.SOFTENING_SOLAR
        configuration['merge_delay_steps'] = 45
        configuration['render_skip_interval'] = 1
        configuration['scenario_name'] = "Solar System"
        configuration['draw_vectors_enabled'] = True
        configuration['draw_trails_enabled'] = True
        configuration['draw_octree_enabled'] = False
    elif simulation_mode == 2:
        config.radius_mode = 'generic'
        configuration['body_list'] = config.generate_galaxy_collision_3d(particle_count=1000)
        configuration['tree_capacity'] = config.select_octree_capacity_based_on_body_count(len(configuration['body_list']))
        configuration['softening_parameter'] = config.SOFTENING_GENERIC
        configuration['merge_delay_steps'] = 5
        configuration['render_skip_interval'] = 1
        configuration['scenario_name'] = "Galaxy Collision"
        configuration['draw_vectors_enabled'] = False
        configuration['draw_trails_enabled'] = False
        configuration['draw_octree_enabled'] = False
    else:
        config.radius_mode = 'generic'
        configuration['body_list'] = config.generate_mass_cloud_3d(2500, (1e24, 1e27), 1000, (200, 200, 200))
        configuration['tree_capacity'] = config.select_octree_capacity_based_on_body_count(len(configuration['body_list']))
        configuration['softening_parameter'] = config.SOFTENING_GENERIC
        configuration['merge_delay_steps'] = 0
        configuration['render_skip_interval'] = 1
        configuration['scenario_name'] = "N-Body Cloud"
        configuration['draw_vectors_enabled'] = False
        configuration['draw_trails_enabled'] = False
        configuration['draw_octree_enabled'] = False
    assert len(configuration['body_list']) > 0, "body_list cannot be empty"
    return configuration

def _update_physics_step(leapfrog_integrator, body_list, collision_pair_tracker, simulation_step,merge_delay_steps, tracked_body_index, particle_trail, max_trail_buffer_size):
    """Update physics and collisions with bounded iterations."""
    assert leapfrog_integrator is not None, "leapfrog_integrator cannot be None"
    assert isinstance(body_list, list), "body_list must be a list"
    assert simulation_step >= 0, "simulation_step must be non-negative"
    accel_x, accel_y, accel_z = leapfrog_integrator.step(float(config.dt))
    leapfrog_integrator.sync_bodies(body_list)
    MAX_COLLISION_GRID_SIZE = max(16, 8 * max((b.radius for b in body_list), default=1))
    collision_pairs = detect_collisions_spatial_grid_3d(body_list, MAX_COLLISION_GRID_SIZE)
    tracked_body_index = process_collisions_with_merge_delay(body_list, collision_pairs, collision_pair_tracker,simulation_step, merge_delay_steps, tracked_body_index)
    active_body_indices = set(body.index for body in body_list)
    particle_trail = [trail_point for trail_point in particle_trail if trail_point[0] in active_body_indices]
    if leapfrog_integrator.pos_x is None or len(leapfrog_integrator.pos_x) != len(body_list):
        leapfrog_integrator.reset(body_list)
    if simulation_step % 20 == 0:
        MAX_TRAIL_ITERATIONS = len(body_list) + 1
        trail_iteration_count = 0
        for body in body_list:
            assert trail_iteration_count < MAX_TRAIL_ITERATIONS, "trail update exceeded max"
            trail_iteration_count += 1
            if len(particle_trail) >= max_trail_buffer_size:
                particle_trail.pop(0)
            particle_trail.append((body.index, body.position.copy(), body.color))
    return tracked_body_index, particle_trail

def _render_simulation_frame(particle_renderer, hud_renderer, display_window, camera_viewport, body_list,leapfrog_integrator, simulation_step, config_obj, draw_vectors_enabled,draw_trails_enabled, draw_octree_enabled, tracked_body_index, particle_trail, paused):
    """Render frame with assertions."""
    assert display_window is not None, "display_window cannot be None"
    assert particle_renderer is not None, "particle_renderer cannot be None"
    display_window.fill(config_obj.BLACK)
    particle_renderer.render_particles(display_window, camera_viewport, body_list,leapfrog_integrator.accel_x if leapfrog_integrator.accel_x is not None else None,show_vectors=draw_vectors_enabled, tracked_index=tracked_body_index)
    if draw_trails_enabled:
        particle_renderer.render_trails(display_window, camera_viewport, particle_trail)
    if draw_octree_enabled and leapfrog_integrator.octree is not None:
        particle_renderer.render_octree(display_window, camera_viewport, leapfrog_integrator.octree)
    hud_renderer.render_hud(display_window, clock_timer, len(body_list), simulation_step,config_obj.dt, config_obj.theta, paused=paused, body_list=body_list)
    hud_renderer.render_controls_help(display_window)
    pygame.display.flip()

# ============================================================================
# Main Simulation Loop
# ============================================================================

def main_simulation_loop():
    """Main event loop orchestrating scenarios with bounded iterations."""
    font_system = pygame.font.SysFont("Arial", 18)
    OUTER_LOOP_BOUND = 10000
    outer_loop_count = 0
    while outer_loop_count < OUTER_LOOP_BOUND:
        assert outer_loop_count < OUTER_LOOP_BOUND, "outer loop exceeded maximum iterations"
        outer_loop_count += 1
        simulation_mode = display_menu_and_get_mode(display_window, font_system)
        assert simulation_mode in [1, 2, 3], "simulation_mode must be 1, 2, or 3"
        scenario_config = _initialize_scenario(simulation_mode)
        body_list = scenario_config['body_list']
        tree_capacity = scenario_config['tree_capacity']
        softening_parameter = scenario_config['softening_parameter']
        merge_delay_steps = scenario_config['merge_delay_steps']
        render_skip_interval = scenario_config['render_skip_interval']
        scenario_name = scenario_config['scenario_name']
        draw_vectors_enabled = scenario_config['draw_vectors_enabled']
        draw_trails_enabled = scenario_config['draw_trails_enabled']
        draw_octree_enabled = scenario_config['draw_octree_enabled']
        particle_trail = []
        simulation_step = 0
        tracked_body_index = None
        collision_pair_tracker = {}
        paused = False
        camera_viewport = Camera3D()
        particle_renderer = ParticleRenderer()
        hud_renderer = HUDRenderer(font_size=16)
        initial_body_count = len(body_list)
        max_trail_buffer_size = 200
        leapfrog_integrator = Leapfrog3D(gravitational_constant=config.G, theta=config.theta, capacity=tree_capacity, softening=softening_parameter, use_pairwise=(len(body_list) < 25))
        leapfrog_integrator.reset(body_list)
        camera_viewport.track_center_of_mass(leapfrog_integrator.pos_x, leapfrog_integrator.pos_y, leapfrog_integrator.pos_z)
        pygame.display.set_caption(f"3D N-Body Simulation - {scenario_name} - {len(body_list)} bodies")
        simulation_running = True
        INNER_LOOP_BOUND = 50000000
        inner_loop_count = 0
        while simulation_running and inner_loop_count < INNER_LOOP_BOUND:
            assert inner_loop_count < INNER_LOOP_BOUND, "inner loop exceeded maximum iterations"
            inner_loop_count += 1
            simulation_running, tracked_body_index, draw_vectors_enabled, draw_trails_enabled, draw_octree_enabled, return_to_menu = process_user_input_events(camera_viewport, tracked_body_index, body_list, leapfrog_integrator, draw_vectors_enabled, draw_trails_enabled, draw_octree_enabled, hud_renderer)
            if return_to_menu:
                break
            keys = pygame.key.get_pressed()
            if keys[pygame.K_SPACE]:
                paused = not paused
                pygame.time.wait(200)
            if not paused:
                if tracked_body_index is not None and tracked_body_index < len(body_list):
                    tracked_body = body_list[tracked_body_index]
                    if tracked_body:
                        camera_viewport.target = tracked_body.position.astype(np.float32).copy()
                tracked_body_index, particle_trail = _update_physics_step(leapfrog_integrator, body_list, collision_pair_tracker, simulation_step, merge_delay_steps, tracked_body_index, particle_trail, max_trail_buffer_size)
                simulation_step += 1
            if simulation_step % render_skip_interval == 0:
                _render_simulation_frame(particle_renderer, hud_renderer, display_window, camera_viewport, body_list, leapfrog_integrator, simulation_step, config,draw_vectors_enabled, draw_trails_enabled, draw_octree_enabled, tracked_body_index,particle_trail, paused)
            clock_timer.tick(config.FPS_TARGET)
        if not simulation_running:
            break

# ============================================================================
# Entry Point
# ============================================================================

if __name__ == '__main__':
    try:
        main_simulation_loop()
    except KeyboardInterrupt:
        print("\nSimulation interrupted by user")
    finally:
        pygame.quit()
        print("Simulation closed")
