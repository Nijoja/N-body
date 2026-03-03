import numpy as np
import time
from functools import wraps

# ============================================================================
# Mathematical Utilities
# ============================================================================

def normalize(vector):
    """Normalize a vector to unit length with assertions."""
    assert vector is not None, "vector cannot be None"
    vector_as_array = np.asarray(vector, dtype=np.float64)
    vector_norm = np.linalg.norm(vector_as_array)
    assert not np.isnan(vector_norm) and not np.isinf(vector_norm), f"norm is invalid: {vector_norm}"
    if vector_norm > 1e-15:
        normalized_result = vector_as_array / vector_norm
        assert abs(np.linalg.norm(normalized_result) - 1.0) < 1e-6, "normalized vector length not 1"
        return normalized_result
    return vector_as_array

def cross_product_3d(vector_a, vector_b):
    """Compute 3D cross product with validation."""
    assert vector_a is not None and vector_b is not None, "vectors cannot be None"
    vector_a_arr = np.asarray(vector_a, dtype=np.float64)
    vector_b_arr = np.asarray(vector_b, dtype=np.float64)
    assert vector_a_arr.shape[-1:] == (3,) and vector_b_arr.shape[-1:] == (3,), "vectors must be 3D"
    result = np.cross(vector_a_arr, vector_b_arr)
    assert result.shape[-1:] == (3,), "cross product result must be 3D"
    return result

def magnitude_3d(vector):
    """Compute magnitude of 3D vector with validation."""
    assert vector is not None, "vector cannot be None"
    vector_arr = np.asarray(vector, dtype=np.float64)
    assert vector_arr.shape[-1:] == (3,), "vector must be 3D"
    result_magnitude = np.linalg.norm(vector_arr)
    assert not np.isnan(result_magnitude) and not np.isinf(result_magnitude), f"magnitude invalid: {result_magnitude}"
    return result_magnitude

def distance_3d(point_a, point_b):
    """Compute Euclidean distance between two 3D points with validation."""
    assert point_a is not None and point_b is not None, "points cannot be None"
    point_a_arr = np.asarray(point_a, dtype=np.float64)
    point_b_arr = np.asarray(point_b, dtype=np.float64)
    assert point_a_arr.shape == (3,) and point_b_arr.shape == (3,), "points must be 3D"
    displacement = point_b_arr - point_a_arr
    result_distance = np.linalg.norm(displacement)
    assert not np.isnan(result_distance), f"distance is NaN"
    return result_distance

# ============================================================================
# Physics Validation
# ============================================================================

def compute_total_energy(pos_x, pos_y, pos_z, vel_x, vel_y, vel_z, mass, gravitational_constant, softening_sq):
    """Compute total mechanical energy with bounds checking and assertions."""
    assert len(mass) > 0, "mass array cannot be empty"
    assert len(pos_x) == len(pos_y) == len(pos_z) == len(mass), "position array length mismatch"
    assert len(vel_x) == len(vel_y) == len(vel_z) == len(mass), "velocity array length mismatch"
    assert gravitational_constant > 0.0, "gravitational_constant must be positive"
    assert softening_sq >= 0.0, "softening_sq must be non-negative"
    kinetic_energy = 0.0
    MAX_LOOP_ITERATIONS = len(mass)
    for particle_idx in range(MAX_LOOP_ITERATIONS):
        assert 0 <= particle_idx < len(mass), f"particle_idx out of bounds: {particle_idx}"
        vel_component_x = vel_x[particle_idx]
        vel_component_y = vel_y[particle_idx]
        vel_component_z = vel_z[particle_idx]
        velocity_squared = vel_component_x**2 + vel_component_y**2 + vel_component_z**2
        kinetic_contribution = 0.5 * mass[particle_idx] * velocity_squared
        kinetic_energy += kinetic_contribution
    potential_energy = 0.0
    for particle_idx_i in range(MAX_LOOP_ITERATIONS):
        assert 0 <= particle_idx_i < len(mass), f"particle_idx_i out of bounds: {particle_idx_i}"
        for particle_idx_j in range(particle_idx_i + 1, MAX_LOOP_ITERATIONS):
            assert 0 <= particle_idx_j < len(mass), f"particle_idx_j out of bounds: {particle_idx_j}"
            displacement_x = pos_x[particle_idx_j] - pos_x[particle_idx_i]
            displacement_y = pos_y[particle_idx_j] - pos_y[particle_idx_i]
            displacement_z = pos_z[particle_idx_j] - pos_z[particle_idx_i]
            distance_squared = displacement_x**2 + displacement_y**2 + displacement_z**2 + softening_sq
            distance = np.sqrt(distance_squared)
            assert distance > 0.0, f"distance must be positive: {distance}"
            potential_contribution = -gravitational_constant * mass[particle_idx_i] * mass[particle_idx_j] / distance
            potential_energy += potential_contribution
    total_energy = kinetic_energy + potential_energy
    assert not np.isnan(total_energy) and not np.isinf(total_energy), f"total_energy invalid: {total_energy}"
    return total_energy

def compute_center_of_mass(pos_x, pos_y, pos_z, mass):
    """Compute center of mass with divide-by-zero protection."""
    assert len(mass) > 0, "mass array cannot be empty"
    assert len(pos_x) == len(pos_y) == len(pos_z) == len(mass), "array length mismatch"
    total_mass = np.sum(mass)
    assert total_mass > 0.0, "total_mass must be positive"
    assert not np.isnan(total_mass) and not np.isinf(total_mass), f"total_mass invalid: {total_mass}"
    inverse_total_mass = 1.0 / total_mass
    com_x = np.sum(pos_x * mass) * inverse_total_mass
    com_y = np.sum(pos_y * mass) * inverse_total_mass
    com_z = np.sum(pos_z * mass) * inverse_total_mass
    result_com = np.array([com_x, com_y, com_z])
    assert not np.any(np.isnan(result_com)) and not np.any(np.isinf(result_com)), "COM contains invalid values"
    return result_com

def compute_angular_momentum(pos_x, pos_y, pos_z, vel_x, vel_y, vel_z, mass):
    """Compute total angular momentum with assertions."""
    assert len(mass) > 0, "mass array cannot be empty"
    assert len(pos_x) == len(pos_y) == len(pos_z) == len(mass), "position array length mismatch"
    assert len(vel_x) == len(vel_y) == len(vel_z) == len(mass), "velocity array length mismatch"
    angular_momentum_vector = np.zeros(3)
    MAX_LOOP_ITERATIONS = len(mass)
    for particle_idx in range(MAX_LOOP_ITERATIONS):
        assert 0 <= particle_idx < len(mass), f"particle_idx out of bounds: {particle_idx}"
        position_vector = np.array([pos_x[particle_idx], pos_y[particle_idx], pos_z[particle_idx]])
        velocity_vector = np.array([vel_x[particle_idx], vel_y[particle_idx], vel_z[particle_idx]])
        cross_product = cross_product_3d(position_vector, velocity_vector)
        angular_momentum_vector += mass[particle_idx] * cross_product
    assert not np.any(np.isnan(angular_momentum_vector)), "angular_momentum contains NaN"
    return angular_momentum_vector

# ============================================================================
# Performance Profiling
# ============================================================================

def timeit(function_to_measure):
    """Measure function execution time with wrapping."""
    @wraps(function_to_measure)
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = function_to_measure(*args, **kwargs)
        elapsed_time = time.time() - start_time
        print(f"{function_to_measure.__name__} took {elapsed_time*1000:.2f} ms")
        return result
    return wrapper

class SimpleProfiler:
    """Basic profiler for tracking function call times."""
    def __init__(self):
        self.times = {}
        self.counts = {}
        self._start_time = {}
    def start(self, key):
        """Start timing a section."""
        assert isinstance(key, str), "key must be string"
        self._start_time[key] = time.time()
    def end(self, key):
        """End timing and record."""
        assert isinstance(key, str), "key must be string"
        if key not in self._start_time:
            return
        elapsed = time.time() - self._start_time[key]
        assert elapsed >= 0.0, "elapsed time cannot be negative"
        if key not in self.times:
            self.times[key] = 0.0
            self.counts[key] = 0
        self.times[key] += elapsed
        self.counts[key] += 1
    def report(self):
        """Print profiling report."""
        print("\n" + "="*50)
        print("Performance Report")
        print("="*50)
        for key in sorted(self.times.keys()):
            total = self.times[key]
            count = self.counts[key]
            assert count > 0, f"count for {key} is zero"
            average = total / count
            print(f"{key:30s}: {total*1000:8.2f} ms total, {average*1000:6.2f} ms avg ({count} calls)")
        print("="*50 + "\n")

# ============================================================================
# Bounds Checking
# ============================================================================

def get_particle_bounds(pos_x, pos_y, pos_z):
    """Get min/max coordinates of all particles with validation."""
    assert len(pos_x) > 0 and len(pos_y) > 0 and len(pos_z) > 0, "position arrays cannot be empty"
    assert len(pos_x) == len(pos_y) == len(pos_z), "position array length mismatch"
    bounds_dict = {
        'x': (float(np.min(pos_x)), float(np.max(pos_x))),
        'y': (float(np.min(pos_y)), float(np.max(pos_y))),
        'z': (float(np.min(pos_z)), float(np.max(pos_z))),
    }
    for coordinate_name, (min_val, max_val) in bounds_dict.items():
        assert min_val <= max_val, f"{coordinate_name} bounds inverted: {min_val} > {max_val}"
    return bounds_dict

def detect_escape_velocity(pos_x, pos_y, pos_z, vel_x, vel_y, vel_z, mass):
    """Identify particles with escape velocity."""
    assert len(mass) > 0, "mass array cannot be empty"
    assert len(pos_x) == len(mass), "position-mass array length mismatch"
    ESCAPE_VELOCITY_THRESHOLD = 0.9
    GRAVITATIONAL_CONSTANT = 6.67430e-11
    total_mass = np.sum(mass)
    assert total_mass > 0.0, "total_mass must be positive"
    center_of_mass = compute_center_of_mass(pos_x, pos_y, pos_z, mass)
    escape_particle_list = []
    MAX_LOOP_ITERATIONS = len(mass)
    for particle_idx in range(MAX_LOOP_ITERATIONS):
        assert 0 <= particle_idx < len(mass), f"particle_idx out of bounds: {particle_idx}"
        position_from_com_x = pos_x[particle_idx] - center_of_mass[0]
        position_from_com_y = pos_y[particle_idx] - center_of_mass[1]
        position_from_com_z = pos_z[particle_idx] - center_of_mass[2]
        distance_from_com = np.sqrt(position_from_com_x**2 + position_from_com_y**2 + position_from_com_z**2)
        particle_velocity_x = vel_x[particle_idx]
        particle_velocity_y = vel_y[particle_idx]
        particle_velocity_z = vel_z[particle_idx]
        particle_speed = np.sqrt(particle_velocity_x**2 + particle_velocity_y**2 + particle_velocity_z**2)
        if distance_from_com > 1e-10:
            escape_velocity_magnitude = np.sqrt(2.0 * GRAVITATIONAL_CONSTANT * total_mass / distance_from_com)
            assert escape_velocity_magnitude > 0.0, f"escape velocity invalid: {escape_velocity_magnitude}"
            speed_to_escape_ratio = particle_speed / escape_velocity_magnitude
            if speed_to_escape_ratio > ESCAPE_VELOCITY_THRESHOLD:
                escape_particle_list.append((particle_idx, speed_to_escape_ratio))
    return escape_particle_list

# ============================================================================
# Color Utilities
# ============================================================================

def mass_to_color(mass, mass_minimum, mass_maximum):
    """Map particle mass to color gradient."""
    assert mass_minimum > 0.0, "mass_minimum must be positive"
    assert mass_maximum >= mass_minimum, "mass_maximum must be >= mass_minimum"
    assert mass > 0.0, "mass must be positive"
    if abs(mass_maximum - mass_minimum) < 1e-15:
        normalized_mass = 0.5
    else:
        logarithm_min = np.log(mass_minimum)
        logarithm_max = np.log(mass_maximum)
        logarithm_mass = np.log(mass)
        normalized_mass = (logarithm_mass - logarithm_min) / (logarithm_max - logarithm_min)
        normalized_mass = np.clip(normalized_mass, 0.0, 1.0)
    if normalized_mass < 0.5:
        red_component = int(255.0 * (normalized_mass * 2.0))
        green_component = 100
        blue_component = int(255.0 * (1.0 - normalized_mass * 2.0))
    else:
        red_component = 255
        green_component = int(100.0 * (1.0 - normalized_mass))
        blue_component = 0
    result_color = (
        np.clip(red_component, 0, 255),
        np.clip(green_component, 0, 255),
        np.clip(blue_component, 0, 255)
    )
    return result_color

def velocity_to_color(vel_x, vel_y, vel_z, velocity_maximum=None):
    """Map velocity magnitude to color."""
    velocity_magnitude = np.sqrt(vel_x**2 + vel_y**2 + vel_z**2)
    if velocity_maximum is None:
        if hasattr(velocity_magnitude, 'max'):
            velocity_maximum = velocity_magnitude.max()
        else:
            velocity_maximum = max(velocity_magnitude) if hasattr(velocity_magnitude, '__iter__') else 1.0
    assert velocity_maximum > 0.0, "velocity_maximum must be positive"
    normalized_velocity = min(1.0, velocity_magnitude / (velocity_maximum + 1e-8))
    red_component = int(255.0 * normalized_velocity)
    green_component = int(255.0 * (1.0 - abs(normalized_velocity - 0.5) * 2.0))
    blue_component = 0
    return (red_component, green_component, blue_component)

# ============================================================================
# System State Snapshots
# ============================================================================

def capture_system_state(pos_x, pos_y, pos_z, vel_x, vel_y, vel_z, mass, radius, color):
    """Capture complete system state with validation."""
    assert len(pos_x) > 0, "position arrays cannot be empty"
    state_snapshot = {
        'positions': np.column_stack([pos_x, pos_y, pos_z]).copy(),
        'velocities': np.column_stack([vel_x, vel_y, vel_z]).copy(),
        'masses': mass.copy(),
        'radii': radius.copy(),
        'colors': color.copy() if hasattr(color, 'copy') else list(color),
        'timestamp': time.time()
    }
    return state_snapshot

def save_state_to_file(state_snapshot, filename):
    """Save system state to file."""
    assert state_snapshot is not None, "state_snapshot cannot be None"
    assert isinstance(filename, str), "filename must be string"
    np.savez(
        filename,
        positions=state_snapshot['positions'],
        velocities=state_snapshot['velocities'],
        masses=state_snapshot['masses'],
        radii=state_snapshot['radii'],
        colors=state_snapshot['colors'],
        timestamp=state_snapshot['timestamp']
    )
    print(f"State saved to {filename}")

def load_state_from_file(filename):
    """Load system state from file."""
    assert isinstance(filename, str), "filename must be string"
    data = np.load(filename)
    loaded_state = {
        'positions': data['positions'],
        'velocities': data['velocities'],
        'masses': data['masses'],
        'radii': data['radii'],
        'colors': data['colors'],
        'timestamp': float(data['timestamp'])
    }
    return loaded_state
