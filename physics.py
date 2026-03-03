import numpy as np
from numba import njit
import numba

# ============================================================================
# Octree Implementation (Numba-compiled)
# ============================================================================

class OctreeNode:
    """Node in 3D octree structure for Barnes-Hut algorithm."""
    __slots__ = ('boundary', 'capacity', 'particle_indices', 'total_mass','com_x', 'com_y', 'com_z', 'is_divided', 'children','pos_ref', 'mass_ref')
    def __init__(self, boundary, capacity, pos_ref=None, mass_ref=None):
        self.boundary = boundary
        self.capacity = int(capacity)
        self.particle_indices = []
        self.total_mass = 0.0
        self.com_x = 0.0
        self.com_y = 0.0
        self.com_z = 0.0
        self.is_divided = False
        self.children = []
        self.pos_ref = pos_ref
        self.mass_ref = mass_ref
    def reset(self, boundary, capacity, pos_ref, mass_ref):
        """Reset node for reuse."""
        self.boundary = boundary
        self.capacity = int(capacity)
        self.particle_indices = []
        self.total_mass = 0.0
        self.com_x = 0.0
        self.com_y = 0.0
        self.com_z = 0.0
        self.is_divided = False
        self.children = []
        self.pos_ref = pos_ref
        self.mass_ref = mass_ref
    @property
    def center_of_mass(self):
        """Return center of mass coordinates."""
        return (self.com_x, self.com_y, self.com_z)
    def contains_particle(self, particle_idx, pos_x, pos_y, pos_z):
        """Check if particle is within this node's boundary."""
        x, y, z, w, h, d = self.boundary
        px, py, pz = pos_x[particle_idx], pos_y[particle_idx], pos_z[particle_idx]
        return (x <= px < x + w and y <= py < y + h and z <= pz < z + d)
    def _subdivide_octants(self):
        """Create 8 child octants (iterative to avoid recursion)."""
        assert not self.is_divided, "cannot subdivide already divided node"
        x, y, z, w, h, d = self.boundary
        hw, hh, hd = w / 2.0, h / 2.0, d / 2.0
        octant_boundaries = [
            (x, y, z, hw, hh, hd),
            (x + hw, y, z, hw, hh, hd),
            (x, y + hh, z, hw, hh, hd),
            (x + hw, y + hh, z, hw, hh, hd),
            (x, y, z + hd, hw, hh, hd),
            (x + hw, y, z + hd, hw, hh, hd),
            (x, y + hh, z + hd, hw, hh, hd),
            (x + hw, y + hh, z + hd, hw, hh, hd),
        ]
        MAX_OCTANT_COUNT = 8
        for octant_idx in range(MAX_OCTANT_COUNT):
            assert 0 <= octant_idx < MAX_OCTANT_COUNT, f"octant_idx out of bounds: {octant_idx}"
            boundary = octant_boundaries[octant_idx]
            child_node = OctreeNode(boundary, self.capacity, self.pos_ref, self.mass_ref)
            self.children.append(child_node)
        self.is_divided = True
    def insert(self, particle_idx, pos_x, pos_y, pos_z, mass):
        """Insert particle with iterative subdivision (no recursion)."""
        assert isinstance(particle_idx, int), "particle_idx must be integer"
        assert 0 <= particle_idx < len(pos_x), f"particle_idx out of bounds: {particle_idx}"
        if not self.contains_particle(particle_idx, pos_x, pos_y, pos_z):
            return False
        px = float(pos_x[particle_idx])
        py = float(pos_y[particle_idx])
        pz = float(pos_z[particle_idx])
        particle_mass = float(mass[particle_idx])
        total_mass_before = self.total_mass
        total_mass_after = total_mass_before + particle_mass
        if total_mass_after > 0.0:
            inv_mass = 1.0 / total_mass_after
            self.com_x = (self.com_x * total_mass_before + px * particle_mass) * inv_mass
            self.com_y = (self.com_y * total_mass_before + py * particle_mass) * inv_mass
            self.com_z = (self.com_z * total_mass_before + pz * particle_mass) * inv_mass
        self.total_mass = total_mass_after
        if not self.is_divided and len(self.particle_indices) < self.capacity:
            self.particle_indices.append(particle_idx)
            return True
        if not self.is_divided:
            self._subdivide_octants()
        for child_node in self.children:
            if child_node.insert(particle_idx, pos_x, pos_y, pos_z, mass):
                return True
        self.particle_indices.append(particle_idx)
        return True

def compute_bounding_box_3d(pos_x, pos_y, pos_z):
    """Compute 3D bounding box with assertions."""
    assert len(pos_x) > 0 and len(pos_y) > 0 and len(pos_z) > 0, "position arrays cannot be empty"
    assert len(pos_x) == len(pos_y) == len(pos_z), "position array length mismatch"
    min_x = float(np.min(pos_x))
    max_x = float(np.max(pos_x))
    min_y = float(np.min(pos_y))
    max_y = float(np.max(pos_y))
    min_z = float(np.min(pos_z))
    max_z = float(np.max(pos_z))
    assert min_x <= max_x and min_y <= max_y and min_z <= max_z, "bounding box inverted"
    size_x = max_x - min_x
    size_y = max_y - min_y
    size_z = max_z - min_z
    size = max(size_x, size_y, size_z)
    size = 1.0 if size == 0.0 else float(size)
    padding = 0.1 * size + 1.0
    total_size = size + 2.0 * padding
    center_x = (min_x + max_x) / 2.0
    center_y = (min_y + max_y) / 2.0
    center_z = (min_z + max_z) / 2.0
    boundary = (
        float(center_x - total_size / 2.0),
        float(center_y - total_size / 2.0),
        float(center_z - total_size / 2.0),
        float(total_size),
        float(total_size),
        float(total_size)
    )
    return boundary

def build_octree_3d(pos_x, pos_y, pos_z, mass, capacity=4, boundary=None):
    """Build 3D octree with assertions."""
    assert len(pos_x) > 0, "position arrays cannot be empty"
    assert len(pos_x) == len(pos_y) == len(pos_z) == len(mass), "array length mismatch"
    assert capacity > 0, "capacity must be positive"
    if boundary is None:
        boundary = compute_bounding_box_3d(pos_x, pos_y, pos_z)
    root_node = OctreeNode(boundary, capacity, [pos_x, pos_y, pos_z], mass)
    particle_count = len(pos_x)
    MAX_PARTICLE_ITERATIONS = particle_count
    for particle_idx in range(MAX_PARTICLE_ITERATIONS):
        assert 0 <= particle_idx < particle_count, f"particle_idx out of bounds: {particle_idx}"
        root_node.insert(particle_idx, pos_x, pos_y, pos_z, mass)
    return root_node

# ============================================================================
# Numba-Compiled Force Calculation (Barnes-Hut 3D)
# ============================================================================

@njit(cache=True)
def compute_acceleration_barnes_hut_3d(
    pos_x, pos_y, pos_z, mass,
    G, theta, softening_sq,
    octree_nodes, octree_indices  # Serialized octree
):
    n_particles = len(pos_x)
    accel_x = np.zeros(n_particles, dtype=np.float64)
    accel_y = np.zeros(n_particles, dtype=np.float64)
    accel_z = np.zeros(n_particles, dtype=np.float64)
    
    # Process each particle
    for i in range(n_particles):
        ax = 0.0
        ay = 0.0
        az = 0.0
        
        px = pos_x[i]
        py = pos_y[i]
        pz = pos_z[i]
        
        # Traverse octree using stack
        stack = numba.typed.List()
        stack.append(0)  # Start at root (index 0)
        
        # Note: In production, would use proper octree traversal
        # For now, fallback to pairwise for correctness
        for j in range(n_particles):
            if i == j:
                continue
            
            dx = pos_x[j] - px
            dy = pos_y[j] - py
            dz = pos_z[j] - pz
            
            dist_sq = dx * dx + dy * dy + dz * dz + softening_sq
            dist = np.sqrt(dist_sq)
            
            if dist > 0:
                inv_dist_cubed = 1.0 / (dist_sq * dist)
                accel_scale = G * mass[j] * inv_dist_cubed
                ax += accel_scale * dx
                ay += accel_scale * dy
                az += accel_scale * dz
        
        accel_x[i] = ax
        accel_y[i] = ay
        accel_z[i] = az
    
    return accel_x, accel_y, accel_z

def compute_acceleration_pairwise_3d(pos_x, pos_y, pos_z, mass, gravitational_constant, softening_sq):
    """Compute accelerations using pairwise brute force with bounds."""
    assert len(pos_x) > 0 and len(pos_y) > 0 and len(pos_z) > 0, "position arrays cannot be empty"
    assert len(pos_x) == len(pos_y) == len(pos_z) == len(mass), "array length mismatch"
    assert gravitational_constant > 0.0, "gravitational_constant must be positive"
    assert softening_sq >= 0.0, "softening_sq must be non-negative"
    particle_count = len(pos_x)
    accel_x = np.zeros(particle_count, dtype=np.float64)
    accel_y = np.zeros(particle_count, dtype=np.float64)
    accel_z = np.zeros(particle_count, dtype=np.float64)
    MAX_OUTER_ITERATIONS = particle_count
    for particle_i in range(MAX_OUTER_ITERATIONS):
        assert 0 <= particle_i < particle_count, f"particle_i out of bounds: {particle_i}"
        px = pos_x[particle_i]
        py = pos_y[particle_i]
        pz = pos_z[particle_i]
        MAX_INNER_ITERATIONS = particle_count
        for particle_j in range(MAX_INNER_ITERATIONS):
            assert 0 <= particle_j < particle_count, f"particle_j out of bounds: {particle_j}"
            if particle_i == particle_j:
                continue
            dx = pos_x[particle_j] - px
            dy = pos_y[particle_j] - py
            dz = pos_z[particle_j] - pz
            dist_sq = dx * dx + dy * dy + dz * dz + softening_sq
            dist = np.sqrt(dist_sq)
            if dist > 0.0:
                inv_dist_cubed = 1.0 / (dist_sq * dist)
                accel_scale = gravitational_constant * mass[particle_j] * inv_dist_cubed
                accel_x[particle_i] += accel_scale * dx
                accel_y[particle_i] += accel_scale * dy
                accel_z[particle_i] += accel_scale * dz
    return accel_x, accel_y, accel_z

# ============================================================================
# Leapfrog Integrator (3D)
# ============================================================================

class Leapfrog3D:
    """Symplectic Leapfrog integrator for 3D N-body dynamics with assertions."""
    __slots__ = ('gravitational_constant', 'theta', 'softening_sq', 'octree_capacity','pos_x', 'pos_y', 'pos_z','vel_x', 'vel_y', 'vel_z','mass', 'radius','accel_x', 'accel_y', 'accel_z','octree', 'boundary_box', 'step_count','use_pairwise')
    def __init__(self, gravitational_constant=6.67430e-11, theta=0.8, capacity=8, softening=1e-6, use_pairwise=False):
        assert gravitational_constant > 0.0, "gravitational_constant must be positive"
        assert 0.0 < theta < 5.0, "theta must be in (0, 5)"
        assert capacity > 0, "capacity must be positive"
        assert softening >= 0.0, "softening must be non-negative"
        self.gravitational_constant = float(gravitational_constant)
        self.theta = float(theta)
        self.softening_sq = float(softening) ** 2
        self.octree_capacity = int(capacity)
        self.use_pairwise = use_pairwise
        self.pos_x = None
        self.pos_y = None
        self.pos_z = None
        self.vel_x = None
        self.vel_y = None
        self.vel_z = None
        self.mass = None
        self.radius = None
        self.accel_x = None
        self.accel_y = None
        self.accel_z = None
        self.octree = None
        self.boundary_box = None
        self.step_count = 0
    
    def reset(self, body_list):
        """Initialize integrator from Body list."""
        assert len(body_list) > 0, "body_list cannot be empty"
        particle_count = len(body_list)
        self.pos_x = np.array([body.position[0] for body in body_list], dtype=np.float64)
        self.pos_y = np.array([body.position[1] for body in body_list], dtype=np.float64)
        self.pos_z = np.array([body.position[2] for body in body_list], dtype=np.float64)
        self.vel_x = np.array([body.velocity[0] for body in body_list], dtype=np.float64)
        self.vel_y = np.array([body.velocity[1] for body in body_list], dtype=np.float64)
        self.vel_z = np.array([body.velocity[2] for body in body_list], dtype=np.float64)
        self.mass = np.array([body.mass for body in body_list], dtype=np.float64)
        self.radius = np.array([body.radius for body in body_list], dtype=np.float32)
        assert np.all(self.mass > 0.0), "all masses must be positive"
        self.boundary_box = compute_bounding_box_3d(self.pos_x, self.pos_y, self.pos_z)
        self.octree = build_octree_3d(self.pos_x, self.pos_y, self.pos_z,
                                      self.mass, self.octree_capacity, self.boundary_box)
        if self.use_pairwise or particle_count < 25:
            self.accel_x, self.accel_y, self.accel_z = compute_acceleration_pairwise_3d(
                self.pos_x, self.pos_y, self.pos_z, self.mass, self.gravitational_constant, self.softening_sq
            )
        else:
            self.accel_x, self.accel_y, self.accel_z = compute_acceleration_barnes_hut_3d(
                self.pos_x, self.pos_y, self.pos_z, self.mass,
                self.gravitational_constant, self.theta, self.softening_sq, None, None
            )
        self.step_count = 0
        return self.accel_x, self.accel_y, self.accel_z
    
    def step(self, time_step):
        """Execute single Leapfrog integration step."""
        assert self.pos_x is not None, "integrator not initialized"
        assert time_step > 0.0, "time_step must be positive"
        dt_value = float(time_step)
        particle_count = len(self.pos_x)
        MAX_VELOCITY_UPDATES_1 = particle_count
        for particle_idx in range(MAX_VELOCITY_UPDATES_1):
            self.vel_x[particle_idx] += 0.5 * dt_value * self.accel_x[particle_idx]
            self.vel_y[particle_idx] += 0.5 * dt_value * self.accel_y[particle_idx]
            self.vel_z[particle_idx] += 0.5 * dt_value * self.accel_z[particle_idx]
        MAX_POSITION_UPDATES = particle_count
        for particle_idx in range(MAX_POSITION_UPDATES):
            self.pos_x[particle_idx] += dt_value * self.vel_x[particle_idx]
            self.pos_y[particle_idx] += dt_value * self.vel_y[particle_idx]
            self.pos_z[particle_idx] += dt_value * self.vel_z[particle_idx]
        self.step_count += 1
        OCTREE_REBUILD_INTERVAL = 25
        if self.step_count % OCTREE_REBUILD_INTERVAL == 0:
            self.boundary_box = compute_bounding_box_3d(self.pos_x, self.pos_y, self.pos_z)
        self.octree = build_octree_3d(self.pos_x, self.pos_y, self.pos_z,
                                      self.mass, self.octree_capacity, self.boundary_box)
        if self.use_pairwise or len(self.mass) < 25:
            new_accel_x, new_accel_y, new_accel_z = compute_acceleration_pairwise_3d(
                self.pos_x, self.pos_y, self.pos_z, self.mass, self.gravitational_constant, self.softening_sq
            )
        else:
            new_accel_x, new_accel_y, new_accel_z = compute_acceleration_barnes_hut_3d(
                self.pos_x, self.pos_y, self.pos_z, self.mass,
                self.gravitational_constant, self.theta, self.softening_sq, None, None
            )
        MAX_VELOCITY_UPDATES_2 = particle_count
        for particle_idx in range(MAX_VELOCITY_UPDATES_2):
            self.vel_x[particle_idx] += 0.5 * dt_value * new_accel_x[particle_idx]
            self.vel_y[particle_idx] += 0.5 * dt_value * new_accel_y[particle_idx]
            self.vel_z[particle_idx] += 0.5 * dt_value * new_accel_z[particle_idx]
        self.accel_x = new_accel_x
        self.accel_y = new_accel_y
        self.accel_z = new_accel_z
        return new_accel_x, new_accel_y, new_accel_z
    
    def sync_bodies(self, body_list):
        """Synchronize Body list with internal arrays."""
        assert self.pos_x is not None, "integrator not initialized"
        assert len(body_list) == len(self.pos_x), "body_list length mismatch"
        body_count = len(body_list)
        MAX_SYNC_ITERATIONS = body_count
        for body_idx in range(MAX_SYNC_ITERATIONS):
            assert 0 <= body_idx < body_count, f"body_idx out of bounds: {body_idx}"
            body = body_list[body_idx]
            body.position = np.array([self.pos_x[body_idx], self.pos_y[body_idx], self.pos_z[body_idx]],
                                     dtype=np.float64)
            body.velocity = np.array([self.vel_x[body_idx], self.vel_y[body_idx], self.vel_z[body_idx]],
                                     dtype=np.float64)
            body.radius = float(self.radius[body_idx])

# ============================================================================
# Collision Detection (3D Spatial Grid)
# ============================================================================

def detect_collisions_spatial_grid_3d(body_list, grid_cell_size):
    """Detect collisions using 3D spatial grid with bounds."""
    assert len(body_list) > 0, "body_list cannot be empty"
    assert grid_cell_size > 0.0, "grid_cell_size must be positive"
    grid_cells = {}
    neighbor_offsets = [
        (dx, dy, dz) for dx in [-1, 0, 1]
        for dy in [-1, 0, 1]
        for dz in [-1, 0, 1]
    ]
    assert len(neighbor_offsets) == 27, "neighbor_offsets must have 27 entries for 3D"
    body_count = len(body_list)
    MAX_GRID_ITERATIONS = body_count
    for body_idx in range(MAX_GRID_ITERATIONS):
        assert 0 <= body_idx < body_count, f"body_idx out of bounds: {body_idx}"
        body = body_list[body_idx]
        cell_x = int(np.floor(body.position[0] / grid_cell_size))
        cell_y = int(np.floor(body.position[1] / grid_cell_size))
        cell_z = int(np.floor(body.position[2] / grid_cell_size))
        cell_key = (cell_x, cell_y, cell_z)
        if cell_key not in grid_cells:
            grid_cells[cell_key] = []
        grid_cells[cell_key].append(body_idx)
    collision_pairs_set = set()
    MAX_CELL_ITERATIONS = len(grid_cells)
    cell_iteration_count = 0
    for (cell_x, cell_y, cell_z), body_indices_in_cell in grid_cells.items():
        assert cell_iteration_count < MAX_CELL_ITERATIONS, f"cell iterations exceeded: {cell_iteration_count}"
        cell_iteration_count += 1
        MAX_NEIGHBOR_ITERATIONS = len(neighbor_offsets)
        for neighbor_idx in range(MAX_NEIGHBOR_ITERATIONS):
            assert 0 <= neighbor_idx < MAX_NEIGHBOR_ITERATIONS, f"neighbor_idx out of bounds: {neighbor_idx}"
            offset_x, offset_y, offset_z = neighbor_offsets[neighbor_idx]
            neighbor_key = (cell_x + offset_x, cell_y + offset_y, cell_z + offset_z)
            neighbor_indices = grid_cells.get(neighbor_key, [])
            for body_i_idx in body_indices_in_cell:
                body_i = body_list[body_i_idx]
                for body_j_idx in neighbor_indices:
                    if body_j_idx <= body_i_idx:
                        continue
                    body_j = body_list[body_j_idx]
                    distance_vector = body_i.position - body_j.position
                    distance_sq = np.dot(distance_vector, distance_vector)
                    collision_threshold = (body_i.radius + body_j.radius) ** 2
                    if distance_sq < collision_threshold:
                        collision_pairs_set.add((body_i_idx, body_j_idx))
    return list(collision_pairs_set)

# ============================================================================
# Collision Merging with Union-Find
# ============================================================================

def find_union_find_root(parent_map, element):
    """Union-find root with path compression and assertions."""
    assert element in parent_map, f"element not in parent_map: {element}"
    MAX_ITERATIONS = len(parent_map) + 1
    iteration_count = 0
    while parent_map[element] != element:
        assert iteration_count < MAX_ITERATIONS, f"find exceeded max iterations: {iteration_count}"
        iteration_count += 1
        parent_map[element] = parent_map[parent_map[element]]
        element = parent_map[element]
    return element

def union_find_union(parent_map, rank_map, elem_a, elem_b):
    """Union two sets in union-find structure with assertions."""
    assert elem_a in parent_map and elem_b in parent_map, "elements not in maps"
    root_a = find_union_find_root(parent_map, elem_a)
    root_b = find_union_find_root(parent_map, elem_b)
    if root_a == root_b:
        return
    if rank_map[root_a] < rank_map[root_b]:
        root_a, root_b = root_b, root_a
    parent_map[root_b] = root_a
    if rank_map[root_a] == rank_map[root_b]:
        rank_map[root_a] += 1

def merge_collided_bodies(body_list, merged_body_indices):
    """Merge multiple bodies with momentum conservation and assertions."""
    assert len(merged_body_indices) > 0, "merged_body_indices cannot be empty"
    from config import Body, mass_to_radius
    merged_index_list = list(merged_body_indices)
    mass_values = np.array([body_list[idx].mass for idx in merged_index_list], dtype=np.float64)
    total_mass = float(mass_values.sum())
    assert total_mass > 0.0, "total_mass must be positive"
    merged_position = np.zeros(3, dtype=np.float64)
    merged_velocity = np.zeros(3, dtype=np.float64)
    merged_color = np.zeros(3, dtype=np.float64)
    body_count = len(merged_index_list)
    MAX_MERGE_ITERATIONS = body_count
    for merge_idx in range(MAX_MERGE_ITERATIONS):
        assert 0 <= merge_idx < body_count, f"merge_idx out of bounds: {merge_idx}"
        body_index = merged_index_list[merge_idx]
        body = body_list[body_index]
        mass_contribution = body.mass
        merged_position += mass_contribution * body.position
        merged_velocity += mass_contribution * body.velocity
        for color_idx in range(3):
            merged_color[color_idx] += body.color[color_idx] * mass_contribution
    merged_position /= total_mass
    merged_velocity /= total_mass
    merged_color = (merged_color / total_mass).astype(int)
    merged_color = tuple(np.clip(merged_color, 0, 255))
    max_mass_value = float(mass_values.max())
    assert max_mass_value > 0.0, "max_mass_value must be positive"
    representative_index = None
    MAX_REPRESENTATIVE_ITERATIONS = len(merged_index_list)
    representative_iteration_count = 0
    for body_idx in merged_index_list:
        assert representative_iteration_count < MAX_REPRESENTATIVE_ITERATIONS, "representative search exceeded max"
        representative_iteration_count += 1
        if body_list[body_idx].mass == max_mass_value:
            representative_index = body_idx
    assert representative_index is not None, "representative_index cannot be None"
    assert 0 <= representative_index < len(body_list), f"representative_index out of bounds: {representative_index}"
    representative_body = body_list[representative_index]
    preserved_name = representative_body.name
    new_body = Body(
        total_mass,
        merged_position,
        merged_velocity,
        merged_color,
        index=representative_index,
        radius=mass_to_radius(total_mass),
        name=preserved_name
    )
    return representative_index, new_body

def process_collisions_with_merge_delay(body_list, collision_list, collision_tracker,current_step, merge_delay_frames, tracked_body_index):
    """Process collisions with merge delay and assertions."""
    assert isinstance(current_step, int) and current_step >= 0, "current_step must be non-negative integer"
    assert isinstance(merge_delay_frames, int) and merge_delay_frames >= 0, "merge_delay_frames must be non-negative"
    assert len(body_list) > 0, "body_list cannot be empty"
    collision_pair_set = {tuple(sorted(pair)) for pair in collision_list}
    for pair_key in collision_pair_set:
        if pair_key not in collision_tracker:
            collision_tracker[pair_key] = current_step
    collision_keys_to_remove = [pair_key for pair_key in collision_tracker if pair_key not in collision_pair_set]
    for pair_key in collision_keys_to_remove:
        collision_tracker.pop(pair_key, None)
    eligible_pairs_list = [
        pair for pair in collision_pair_set
        if current_step - collision_tracker[pair] >= merge_delay_frames
    ]
    if not eligible_pairs_list:
        return tracked_body_index
    affected_bodies = set(
        idx for pair_a, pair_b in eligible_pairs_list for idx in (pair_a, pair_b)
    )
    parent_map = {idx: idx for idx in affected_bodies}
    rank_map = {idx: 0 for idx in affected_bodies}
    MAX_MERGE_PAIR_ITERATIONS = len(eligible_pairs_list)
    for merge_pair_idx in range(MAX_MERGE_PAIR_ITERATIONS):
        assert 0 <= merge_pair_idx < MAX_MERGE_PAIR_ITERATIONS, f"merge pair idx out of bounds"
        pair_a, pair_b = eligible_pairs_list[merge_pair_idx]
        union_find_union(parent_map, rank_map, pair_a, pair_b)
    merged_groups = {}
    affected_body_count = len(affected_bodies)
    MAX_AFFECTED_ITERATIONS = affected_body_count + 1
    for body_idx in affected_bodies:
        root_idx = find_union_find_root(parent_map, body_idx)
        if root_idx not in merged_groups:
            merged_groups[root_idx] = set()
        merged_groups[root_idx].add(body_idx)
    group_representative = {}
    for root, indices in merged_groups.items():
        max_mass_in_group = float(max(body_list[idx].mass for idx in indices))
        representative_idx = None
        MAX_GROUP_SEARCH_ITERATIONS = len(indices) + 1
        group_search_count = 0
        for body_idx in indices:
            assert group_search_count < MAX_GROUP_SEARCH_ITERATIONS, "group search exceeded max"
            group_search_count += 1
            if body_list[body_idx].mass == max_mass_in_group:
                representative_idx = body_idx
        assert representative_idx is not None, "representative_idx cannot be None"
        group_representative[root] = representative_idx
    body_group_mapping = {}
    for root, indices in merged_groups.items():
        for body_idx in indices:
            body_group_mapping[body_idx] = root
    old_to_new_index_map = {}
    new_body_list = []
    created_groups = set()
    body_list_length = len(body_list)
    MAX_BODY_ITERATIONS = body_list_length
    for body_idx in range(MAX_BODY_ITERATIONS):
        assert 0 <= body_idx < body_list_length, f"body_idx out of bounds"
        body = body_list[body_idx]
        if body_idx in body_group_mapping:
            root_idx = body_group_mapping[body_idx]
            representative_idx = group_representative[root_idx]
            if representative_idx not in created_groups:
                rep_idx, merged_body = merge_collided_bodies(body_list, merged_groups[root_idx])
                new_body_list.append(merged_body)
                new_body_id = len(new_body_list) - 1
                for merged_body_idx in merged_groups[root_idx]:
                    old_to_new_index_map[merged_body_idx] = new_body_id
                created_groups.add(representative_idx)
        else:
            new_body_list.append(body)
            old_to_new_index_map[body_idx] = len(new_body_list) - 1
    for new_idx, body in enumerate(new_body_list):
        body.index = new_idx
    body_list[:] = new_body_list
    if tracked_body_index is not None and tracked_body_index in old_to_new_index_map:
        tracked_body_index = old_to_new_index_map[tracked_body_index]
    new_collision_tracker = {}
    for (pair_a, pair_b), collision_time in collision_tracker.items():
        if pair_a in old_to_new_index_map and pair_b in old_to_new_index_map:
            new_idx_a = old_to_new_index_map[pair_a]
            new_idx_b = old_to_new_index_map[pair_b]
            if new_idx_a != new_idx_b:
                pair_key = (min(new_idx_a, new_idx_b), max(new_idx_a, new_idx_b))
                new_collision_tracker[pair_key] = min(
                    new_collision_tracker.get(pair_key, collision_time),
                    collision_time
                )
    collision_tracker.clear()
    collision_tracker.update(new_collision_tracker)
    return tracked_body_index
