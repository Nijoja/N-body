import pygame
import numpy as np
from config import WIDTH, HEIGHT, BLACK

class Camera3D:
    __slots__ = (
        'position', 'target', 'up',
        'fov', 'near', 'far',
        'zoom', 'pan_speed', 'rotation_speed',
        'yaw', 'pitch',
        'last_hud_update_ms', 'hud_text_cache'
    )
    def __init__(self, fov=45.0, near=0.1, far=100000.0):
        assert 0.0 < fov < 180.0, f"fov out of range: {fov}"
        assert 0.0 < near < far, f"near={near} must be < far={far}"
        self.position = np.array([0.0, 0.0, 150.0], dtype=np.float32)
        self.target = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        self.up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        self.fov = float(fov)
        self.near = float(near)
        self.far = float(far)
        self.zoom = 1.0
        self.pan_speed = 20.0
        self.rotation_speed = 0.01
        self.yaw = 0.0
        self.pitch = 0.0
        self.last_hud_update_ms = 0
        self.hud_text_cache = {}
    
    def _compute_view_vectors(self):
        """Compute forward, right, and up view vectors with assertions."""
        forward_vector = self.target - self.position
        forward_norm = np.linalg.norm(forward_vector) + 1e-8
        assert forward_norm > 1e-8, f"forward norm too small: {forward_norm}"
        forward_unit = forward_vector / forward_norm
        right_vector = np.cross(forward_unit, self.up)
        right_norm = np.linalg.norm(right_vector) + 1e-8
        assert right_norm > 1e-8, f"right norm too small: {right_norm}"
        right_unit = right_vector / right_norm
        up_vector = np.cross(right_unit, forward_unit)
        return forward_unit, right_unit, up_vector
    def world_to_screen(self, world_position, screen_width, screen_height):
        """Project 3D world position to 2D screen with mathematical guardrails."""
        assert screen_width > 0 and screen_height > 0, "screen dimensions must be positive"
        assert not np.any(np.isnan(world_position)), "world_position contains NaN"
        world_point = np.array(world_position, dtype=np.float32)
        camera_position_offset = world_point - self.position
        forward_unit, right_unit, up_vector = self._compute_view_vectors()
        distance_along_forward = float(np.dot(camera_position_offset, forward_unit))
        distance_along_right = float(np.dot(camera_position_offset, right_unit))
        distance_along_up = float(np.dot(camera_position_offset, up_vector))
        NEAR_CLIP_PLANE = 0.1
        if distance_along_forward > NEAR_CLIP_PLANE:
            CAMERA_PLANE_HEIGHT = float(screen_height / 2.0)
            fov_half_radians = np.radians(self.fov / 2.0)
            assert 0.0 < fov_half_radians < np.pi / 2.0, f"fov_half_radians out of range: {fov_half_radians}"
            scale_factor = CAMERA_PLANE_HEIGHT / np.tan(fov_half_radians)
            assert scale_factor > 0.0, f"scale_factor invalid: {scale_factor}"
            screen_point_x = float(screen_width / 2.0) + (distance_along_right / distance_along_forward) * scale_factor * self.zoom
            screen_point_y = float(screen_height / 2.0) - (distance_along_up / distance_along_forward) * scale_factor * self.zoom
            depth_value = distance_along_forward
        else:
            screen_point_x = -1000.0
            screen_point_y = -1000.0
            depth_value = 1e10
        result_screen_position = np.array([screen_point_x, screen_point_y], dtype=np.float32)
        assert not np.any(np.isnan(result_screen_position)), "result contains NaN"
        return result_screen_position, depth_value
    
    def screen_to_world(self, screen_position, screen_width, screen_height, depth=1.0):
        """Back-project 2D screen to 3D world with validation."""
        assert screen_width > 0 and screen_height > 0, "screen dimensions must be positive"
        assert depth > 0.0, "depth must be positive"
        norm_x = (screen_position[0] - screen_width / 2.0) / (screen_width / 2.0)
        norm_y = -(screen_position[1] - screen_height / 2.0) / (screen_height / 2.0)
        fov_half_radians = np.radians(self.fov / 2.0)
        assert 0.0 < fov_half_radians < np.pi / 2.0, f"fov_half_radians out of range: {fov_half_radians}"
        cam_x = norm_x * depth * np.tan(fov_half_radians) / self.zoom
        cam_y = norm_y * depth * np.tan(fov_half_radians) / self.zoom
        forward_vector = self.target - self.position
        forward_norm = np.linalg.norm(forward_vector) + 1e-8
        forward_unit = forward_vector / forward_norm
        right_vector = np.cross(forward_unit, self.up)
        right_norm = np.linalg.norm(right_vector) + 1e-8
        right_unit = right_vector / right_norm
        up_vector = np.cross(right_unit, forward_unit)
        world_point = self.position + forward_unit * depth + right_unit * cam_x + up_vector * cam_y
        return world_point
    
    def apply_keyboard_pan(self):
        """Pan camera with keyboard input and assertions."""
        forward_vector = self.target - self.position
        forward_norm = np.linalg.norm(forward_vector) + 1e-8
        forward_unit = forward_vector / forward_norm
        right_vector = np.cross(forward_unit, self.up)
        right_norm = np.linalg.norm(right_vector) + 1e-8
        right_unit = right_vector / right_norm
        pan_displacement = np.zeros(3, dtype=np.float32)
        keys = pygame.key.get_pressed()
        MAX_PAN_ITERATIONS = 4
        pan_iteration_count = 0
        if keys[pygame.K_RIGHT]:
            pan_displacement += right_unit * self.pan_speed
            pan_iteration_count += 1
        if keys[pygame.K_LEFT]:
            pan_displacement -= right_unit * self.pan_speed
            pan_iteration_count += 1
        if keys[pygame.K_UP]:
            pan_displacement += forward_unit * self.pan_speed
            pan_iteration_count += 1
        if keys[pygame.K_DOWN]:
            pan_displacement -= forward_unit * self.pan_speed
            pan_iteration_count += 1
        assert pan_iteration_count <= MAX_PAN_ITERATIONS, f"pan iterations exceeded: {pan_iteration_count}"
        self.position += pan_displacement
        self.target += pan_displacement
    
    def apply_mouse_rotation(self, mouse_delta_x, mouse_delta_y):
        """Apply trackball rotation with angle guards."""
        delta_x = float(mouse_delta_x)
        delta_y = float(mouse_delta_y)
        self.yaw += delta_x * self.rotation_speed
        self.pitch += delta_y * self.rotation_speed
        PITCH_MIN = -np.pi / 2.0 + 0.1
        PITCH_MAX = np.pi / 2.0 - 0.1
        self.pitch = np.clip(self.pitch, PITCH_MIN, PITCH_MAX)
        distance_to_target = np.linalg.norm(self.position - self.target)
        assert distance_to_target > 0.0, f"distance_to_target invalid: {distance_to_target}"
        camera_offset_x = distance_to_target * np.sin(self.yaw) * np.cos(self.pitch)
        camera_offset_y = distance_to_target * np.sin(self.pitch)
        camera_offset_z = distance_to_target * np.cos(self.yaw) * np.cos(self.pitch)
        camera_offset = np.array([camera_offset_x, camera_offset_y, camera_offset_z], dtype=np.float32)
        self.position = self.target + camera_offset
    
    def apply_mouse_wheel_zoom(self, wheel_direction):
        """Adjust zoom level with bounds."""
        assert wheel_direction != 0, "wheel_direction cannot be zero"
        ZOOM_FACTOR_IN = 0.9
        ZOOM_FACTOR_OUT = 1.1
        ZOOM_MIN = 0.1
        ZOOM_MAX = 10.0
        zoom_multiplier = ZOOM_FACTOR_IN if wheel_direction > 0 else ZOOM_FACTOR_OUT
        self.zoom *= zoom_multiplier
        self.zoom = np.clip(self.zoom, ZOOM_MIN, ZOOM_MAX)
        assert ZOOM_MIN <= self.zoom <= ZOOM_MAX, f"zoom out of bounds: {self.zoom}"
    
    def track_center_of_mass(self, pos_x_array, pos_y_array, pos_z_array):
        """Auto-focus camera on system center of mass with validation."""
        assert len(pos_x_array) > 0 and len(pos_y_array) > 0 and len(pos_z_array) > 0, "position arrays cannot be empty"
        center_x = float(np.mean(pos_x_array))
        center_y = float(np.mean(pos_y_array))
        center_z = float(np.mean(pos_z_array))
        self.target = np.array([center_x, center_y, center_z], dtype=np.float32)
        max_deviation_x = np.max(np.abs(pos_x_array - center_x))
        max_deviation_y = np.max(np.abs(pos_y_array - center_y))
        max_deviation_z = np.max(np.abs(pos_z_array - center_z))
        max_distance_from_center = np.sqrt(max_deviation_x**2 + max_deviation_y**2 + max_deviation_z**2)
        if max_distance_from_center > 1e-6:
            fov_half_radians = np.radians(self.fov / 2.0)
            camera_distance = max_distance_from_center / np.tan(fov_half_radians) * 2.5
        else:
            camera_distance = 100.0
        assert camera_distance > 0.0, f"camera_distance invalid: {camera_distance}"
        self.pitch = -0.3
        self.yaw = 0.0
        camera_offset_x = camera_distance * np.sin(self.yaw) * np.cos(self.pitch)
        camera_offset_y = camera_distance * np.sin(self.pitch)
        camera_offset_z = camera_distance * np.cos(self.yaw) * np.cos(self.pitch)
        camera_offset = np.array([camera_offset_x, camera_offset_y, camera_offset_z], dtype=np.float32)
        self.position = self.target + camera_offset
    
    def get_visible_bounds(self, screen_width, screen_height):
        """Get 3D bounding box of visible region with assertions."""
        assert screen_width > 0 and screen_height > 0, "screen dimensions must be positive"
        near_plane_distance = self.near
        far_plane_distance = self.far
        corner_count = 4
        corner_indices = [
            (0, 0),
            (screen_width, 0),
            (0, screen_height),
            (screen_width, screen_height)
        ]
        near_corner_positions = []
        for corner_idx in range(corner_count):
            corner_screen_pos = np.array(corner_indices[corner_idx])
            corner_world_pos = self.screen_to_world(corner_screen_pos, screen_width, screen_height, near_plane_distance)
            near_corner_positions.append(corner_world_pos)
        positions_array = np.array(near_corner_positions)
        bounds_dict = {
            'min': positions_array.min(axis=0),
            'max': positions_array.max(axis=0)
        }
        return bounds_dict

class ParticleRenderer:
    __slots__ = ('transparency_enabled',)
    def __init__(self):
        self.transparency_enabled = True
    def _collect_particle_data(self, display_surface, camera, body_list):
        """Collect visible particles with depth and position data."""
        assert len(body_list) > 0, "body_list cannot be empty"
        particle_data_list = []
        screen_width = display_surface.get_width()
        screen_height = display_surface.get_height()
        OFF_SCREEN_MARGIN = 100
        CLIP_PLANE_NEAR = 0.1
        MAX_PARTICLES = len(body_list)
        for particle_idx in range(MAX_PARTICLES):
            assert 0 <= particle_idx < MAX_PARTICLES, f"particle_idx out of bounds: {particle_idx}"
            body = body_list[particle_idx]
            screen_pos, depth = camera.world_to_screen(body.position, screen_width, screen_height)
            if screen_pos[0] < -OFF_SCREEN_MARGIN or screen_pos[0] > screen_width + OFF_SCREEN_MARGIN:
                continue
            if screen_pos[1] < -OFF_SCREEN_MARGIN or screen_pos[1] > screen_height + OFF_SCREEN_MARGIN:
                continue
            if depth < CLIP_PLANE_NEAR:
                continue
            particle_entry = {
                'index': particle_idx,
                'screen_pos': screen_pos,
                'depth': depth,
                'body': body,
                'radius': max(1, int(body.radius * camera.zoom))
            }
            particle_data_list.append(particle_entry)
        return particle_data_list
    def _render_particle_list(self, display_surface, particle_data, accel_array, show_vectors, tracked_index, camera):
        """Render list of particles with optional vector visualization."""
        assert len(particle_data) >= 0, "particle_data cannot be negative length"
        for pdata in particle_data:
            body = pdata['body']
            screen_coords = tuple(np.clip(pdata['screen_pos'], -1000, 10000).astype(int))
            radius = pdata['radius']
            pygame.draw.circle(display_surface, body.color, screen_coords, radius)
            if tracked_index is not None and pdata['index'] == tracked_index:
                highlight_radius = radius + 5
                pygame.draw.circle(display_surface, (255, 255, 255), screen_coords, highlight_radius, 2)
            if show_vectors and accel_array is not None and pdata['index'] < len(accel_array):
                accel = accel_array[pdata['index']]
                accel_magnitude = np.linalg.norm(accel)
                if accel_magnitude > 1000.0:
                    accel_unit = accel / (accel_magnitude + 1e-8)
                    endpoint_world = body.position + accel_unit * 5.0
                    endpoint_screen, _ = camera.world_to_screen(
                        endpoint_world,
                        display_surface.get_width(),
                        display_surface.get_height()
                    )
                    pygame.draw.line(
                        display_surface,
                        (200, 200, 200),
                        screen_coords,
                        tuple(endpoint_screen.astype(int)),
                        2
                    )
    def render_particles(self, display_surface, camera, body_list, accel_array=None, show_vectors=False, tracked_index=None):
        """Render all particles with depth sorting."""
        assert len(body_list) > 0, "body_list cannot be empty"
        particle_data = self._collect_particle_data(display_surface, camera, body_list)
        particle_data.sort(key=lambda x: x['depth'], reverse=True)
        self._render_particle_list(display_surface, particle_data, accel_array, show_vectors, tracked_index, camera)
    
    def render_trails(self, display_surface, camera, particle_trails):
        """Render particle trail breadcrumbs."""
        assert particle_trails is not None, "particle_trails cannot be None"
        screen_width = display_surface.get_width()
        screen_height = display_surface.get_height()
        MAX_TRAIL_ITERATIONS = len(particle_trails)
        for trail_iteration in range(MAX_TRAIL_ITERATIONS):
            assert 0 <= trail_iteration < MAX_TRAIL_ITERATIONS, f"trail_iteration out of bounds: {trail_iteration}"
            trail_point = particle_trails[trail_iteration]
            body_index, trail_position, trail_color = trail_point
            trail_screen_pos, depth = camera.world_to_screen(trail_position, screen_width, screen_height)
            trail_x = int(trail_screen_pos[0])
            trail_y = int(trail_screen_pos[1])
            MIN_SCREEN_X = 0
            MAX_SCREEN_X = screen_width
            MIN_SCREEN_Y = 0
            MAX_SCREEN_Y = screen_height
            NEAR_CLIP = 0.1
            if MIN_SCREEN_X <= trail_x < MAX_SCREEN_X and MIN_SCREEN_Y <= trail_y < MAX_SCREEN_Y and depth > NEAR_CLIP:
                pygame.draw.circle(display_surface, trail_color, (trail_x, trail_y), 1)
    
    def render_octree(self, display_surface, camera, octree_root):
        """Render octree structure as wireframe boxes using iterative traversal."""
        assert display_surface is not None, "display_surface cannot be None"
        assert camera is not None, "camera cannot be None"
        assert octree_root is not None, "octree_root cannot be None"
        
        screen_width = display_surface.get_width()
        screen_height = display_surface.get_height()
        OCTREE_COLOR = (100, 100, 100)
        NEAR_CLIP = 0.1
        MAX_STACK_DEPTH = 64
        
        node_stack = [octree_root]
        stack_size = 1
        
        while len(node_stack) > 0:
            assert stack_size <= MAX_STACK_DEPTH, f"octree stack depth exceeded: {stack_size}"
            node = node_stack.pop()
            stack_size = len(node_stack)
            
            assert node is not None, "node cannot be None during octree traversal"
            
            x, y, z, w, h, d = node.boundary
            corners = [(x, y, z), (x + w, y, z), (x + w, y + h, z), (x, y + h, z),
                       (x, y, z + d), (x + w, y, z + d), (x + w, y + h, z + d), (x, y + h, z + d)]
            
            screen_corners = []
            valid_corner_count = 0
            MAX_CORNER_ITERATIONS = len(corners)
            for corner_idx in range(MAX_CORNER_ITERATIONS):
                assert 0 <= corner_idx < MAX_CORNER_ITERATIONS, f"corner_idx out of bounds: {corner_idx}"
                corner = corners[corner_idx]
                screen_pos, corner_depth = camera.world_to_screen(
                    np.array(corner, dtype=np.float32),
                    screen_width,
                    screen_height
                )
                if corner_depth > NEAR_CLIP:
                    screen_corners.append(tuple(np.clip(screen_pos, -1000, 10000).astype(int)))
                    valid_corner_count += 1
                else:
                    screen_corners.append(None)
            
            if valid_corner_count > 0:
                for edge_idx in range(4):
                    p1 = screen_corners[edge_idx]
                    p2 = screen_corners[(edge_idx + 1) % 4]
                    if p1 is not None and p2 is not None:
                        pygame.draw.line(display_surface, OCTREE_COLOR, p1, p2, 1)
                for edge_idx in range(4):
                    p1 = screen_corners[4 + edge_idx]
                    p2 = screen_corners[4 + (edge_idx + 1) % 4]
                    if p1 is not None and p2 is not None:
                        pygame.draw.line(display_surface, OCTREE_COLOR, p1, p2, 1)
                for edge_idx in range(4):
                    p1 = screen_corners[edge_idx]
                    p2 = screen_corners[4 + edge_idx]
                    if p1 is not None and p2 is not None:
                        pygame.draw.line(display_surface, OCTREE_COLOR, p1, p2, 1)
            
            if node.is_divided:
                children_count = len(node.children)
                assert children_count == 8, f"octree node should have exactly 8 children, got {children_count}"
                
                MAX_CHILDREN_ITERATIONS = children_count
                for child_idx in range(MAX_CHILDREN_ITERATIONS - 1, -1, -1):
                    assert 0 <= child_idx < MAX_CHILDREN_ITERATIONS, f"child_idx out of bounds: {child_idx}"
                    child_node = node.children[child_idx]
                    if child_node is not None:
                        node_stack.append(child_node)
                        stack_size = len(node_stack)
                        assert stack_size <= MAX_STACK_DEPTH, f"octree stack depth exceeded: {stack_size}"

class Scoreboard:
    """Scoreboard displaying top 10 masses with rank tracking and click detection."""
    __slots__ = ('font', 'top_ten_bodies', 'body_rectangles', 'entryCount', 'last_update_step', 'previous_rank_map', 'rank_change_map', 'current_rank_map', 'previous_rank_map_temp')
    def __init__(self, font_size=14):
        assert font_size > 0, "font_size must be positive"
        self.font = pygame.font.SysFont("Arial", font_size, bold=False)
        self.top_ten_bodies = []
        self.body_rectangles = []
        self.entryCount = 0
        self.last_update_step = -1
        self.previous_rank_map = {}
        self.rank_change_map = {}
        self.current_rank_map = {}
        self.previous_rank_map_temp = {}
    def update_top_ten(self, body_list, current_step):
        """Update top 10 masses list with rank tracking."""
        assert isinstance(body_list, list), "body_list must be a list"
        assert current_step >= 0, "current_step must be non-negative"
        if len(body_list) == 0:
            self.top_ten_bodies = []
            self.entryCount = 0
            return
        sorted_bodies = sorted(body_list, key=lambda b: b.mass, reverse=True)
        maximum_entries = min(10, len(sorted_bodies))
        assert 0 <= maximum_entries <= 10, f"maximum_entries out of bounds: {maximum_entries}"
        self.current_rank_map.clear()
        current_rank = 1
        MAX_RANK_ITERATIONS = maximum_entries + 1
        rank_iteration_count = 0
        for body_idx in range(maximum_entries):
            assert rank_iteration_count < MAX_RANK_ITERATIONS, "rank mapping exceeded max"
            rank_iteration_count += 1
            body = sorted_bodies[body_idx]
            self.current_rank_map[body.index] = current_rank
            current_rank += 1
        self.rank_change_map.clear()
        MAX_CHANGE_CHECK_ITERATIONS = maximum_entries + 1
        change_check_count = 0
        for body_idx in range(maximum_entries):
            assert change_check_count < MAX_CHANGE_CHECK_ITERATIONS, "change check exceeded max"
            change_check_count += 1
            body = sorted_bodies[body_idx]
            if body.index in self.previous_rank_map:
                previous_rank = self.previous_rank_map[body.index]
                current_rank_val = self.current_rank_map[body.index]
                if current_rank_val < previous_rank:
                    self.rank_change_map[body.index] = "↑"
                elif current_rank_val > previous_rank:
                    self.rank_change_map[body.index] = "↓"
                else:
                    self.rank_change_map[body.index] = "→"
            else:
                self.rank_change_map[body.index] = "●"
        self.previous_rank_map_temp.clear()
        MAX_COPY_ITERATIONS = len(self.current_rank_map) + 1
        copy_iteration_count = 0
        for key, value in self.current_rank_map.items():
            assert copy_iteration_count < MAX_COPY_ITERATIONS, "copy operation exceeded max"
            copy_iteration_count += 1
            self.previous_rank_map_temp[key] = value
        self.previous_rank_map, self.previous_rank_map_temp = self.previous_rank_map_temp, self.previous_rank_map
        self.top_ten_bodies = sorted_bodies[:maximum_entries]
        self.entryCount = maximum_entries
        self.last_update_step = current_step
    def render_scoreboard(self, display_surface):
        """Render scoreboard with entries, rank indicators, and color-coded changes."""
        assert display_surface is not None, "display_surface cannot be None"
        self.body_rectangles = []
        scoreboard_width = 300
        entry_height = 22
        padding = 15
        starting_x_position = display_surface.get_width() - scoreboard_width - padding
        starting_y_position = padding
        title_text = self.font.render("TOP 10 MASSES", True, (255, 200, 100))
        display_surface.blit(title_text, (starting_x_position, starting_y_position))
        current_y = starting_y_position + 25
        MAX_RENDER_ITERATIONS = self.entryCount + 1
        render_iteration_count = 0
        for rank_index in range(self.entryCount):
            assert render_iteration_count < MAX_RENDER_ITERATIONS, "scoreboard render exceeded max"
            render_iteration_count += 1
            body = self.top_ten_bodies[rank_index]
            rank_position = rank_index + 1
            mass_value_exponent = np.log10(body.mass) if body.mass > 0 else 0
            rank_indicator = self.rank_change_map.get(body.index, "·")
            entry_text = f"{rank_position:2d}. {body.name:10s} {rank_indicator} ({mass_value_exponent:.1f})"
            if rank_indicator == "↑":
                entry_color = (100, 255, 100)
            elif rank_indicator == "↓":
                entry_color = (255, 100, 100)
            else:
                entry_color = (200, 200, 200)
            rendered_text = self.font.render(entry_text, True, entry_color)
            entry_rectangle = rendered_text.get_rect()
            entry_rectangle.x = starting_x_position
            entry_rectangle.y = current_y
            self.body_rectangles.append((entry_rectangle.copy(), body.index))
            display_surface.blit(rendered_text, (entry_rectangle.x, entry_rectangle.y))
            current_y += entry_height
    def get_body_index_from_click(self, mouse_position):
        """Get body index if mouse clicked on a scoreboard entry."""
        assert isinstance(mouse_position, (tuple, list)), "mouse_position must be tuple or list"
        assert len(mouse_position) == 2, "mouse_position must be 2D"
        clicked_body_index = None
        MAX_RECT_ITERATIONS = len(self.body_rectangles) + 1
        rect_iteration_count = 0
        for entry_rect, body_idx in self.body_rectangles:
            assert rect_iteration_count < MAX_RECT_ITERATIONS, "rect check exceeded max"
            rect_iteration_count += 1
            if entry_rect.collidepoint(mouse_position):
                clicked_body_index = body_idx
        assert clicked_body_index is None or isinstance(clicked_body_index, (int, np.integer)), "clicked_body_index invalid"
        return clicked_body_index

class HUDRenderer:
    """HUD rendering with caching and scoreboard support."""
    __slots__ = ('font', 'last_update_ms', 'text_cache', 'update_frequency', 'scoreboard')
    def __init__(self, font_size=18, update_frequency=4):
        assert font_size > 0, "font_size must be positive"
        assert update_frequency > 0, "update_frequency must be positive"
        self.font = pygame.font.SysFont("Arial", font_size, bold=True)
        self.last_update_ms = 0
        self.text_cache = {}
        self.update_frequency = int(update_frequency)
        scoreboard_font_size = max(12, font_size - 4)
        self.scoreboard = Scoreboard(font_size=scoreboard_font_size)
    def update_scoreboard(self, body_list, current_step):
        """Update scoreboard with current body list."""
        assert isinstance(body_list, list), "body_list must be a list"
        assert current_step >= 0, "current_step must be non-negative"
        self.scoreboard.update_top_ten(body_list, current_step)
    def render_hud(self, display_surface, clock, body_count, simulation_step, dt_value, theta_value, paused=False, body_list=None):
        """Render HUD with FPS, parameters, and scoreboard."""
        assert body_count >= 0, "body_count must be non-negative"
        assert simulation_step >= 0, "simulation_step must be non-negative"
        assert dt_value > 0.0, "dt_value must be positive"
        assert theta_value > 0.0, "theta_value must be positive"
        if body_list is not None:
            assert isinstance(body_list, list), "body_list must be a list or None"
            self.update_scoreboard(body_list, simulation_step)
        current_time = pygame.time.get_ticks()
        update_interval = int(1000.0 / self.update_frequency)
        if current_time - self.last_update_ms > update_interval:
            self.text_cache['fps'] = self.font.render(f"FPS: {clock.get_fps():.1f}", True, (50, 255, 100))
            self.text_cache['bodies'] = self.font.render(f"Bodies: {body_count}", True, (100, 200, 255))
            self.text_cache['step'] = self.font.render(f"Step: {simulation_step}", True, (255, 200, 100))
            self.text_cache['dt'] = self.font.render(f"dt: {dt_value:.2e}", True, (255, 200, 100))
            self.text_cache['theta'] = self.font.render(f"theta: {theta_value:.2f}", True, (255, 150, 150))
            self.last_update_ms = current_time
        y_position = 10
        HUD_ELEMENT_KEYS = ['fps', 'bodies', 'step', 'dt', 'theta']
        for element_key in HUD_ELEMENT_KEYS:
            if element_key in self.text_cache:
                display_surface.blit(self.text_cache[element_key], (10, y_position))
                y_position += 25
        if body_list is not None:
            self.scoreboard.render_scoreboard(display_surface)
        if paused:
            pause_text = self.font.render("PAUSED [SPACE to resume]", True, (255, 100, 100))
            text_rect = pause_text.get_rect()
            text_rect.center = (display_surface.get_width() // 2, 50)
            background_rect = text_rect.inflate(20, 10)
            background_surface = pygame.Surface(background_rect.size)
            background_surface.set_alpha(200)
            background_surface.fill((50, 50, 50))
            display_surface.blit(background_surface, background_rect)
            display_surface.blit(pause_text, text_rect)
    def render_controls_help(self, display_surface):
        """Render control instructions at bottom."""
        help_text = "Controls: [V]=Vectors [T]=Trails [O]=Octree | Arrow=Pan, Mouse=Rotate, Scroll=Zoom, Click=Select, [SPACE]=Pause, [Q]=Quit"
        help_rendered = self.font.render(help_text, True, (150, 150, 150))
        screen_height = display_surface.get_height()
        display_surface.blit(help_rendered, (10, screen_height - 30))
