import numpy as np

G = 6.67430e-11
dt = 0.0001
theta = 0.8
SOFTENING_SOLAR = 1e-6
SOFTENING_GENERIC = 10
SCALE = 1e-9
WIDTH = 1920
HEIGHT = 1080
FPS_TARGET = 120
BLACK = (15, 15, 15)
ALPHA_SOLAR = 2
BETA_SOLAR = 12.5
MIN_SOLAR = 2
MAX_SOLAR = 25
ALPHA_GENERIC = 2
BETA_GENERIC = 15
MIN_GENERIC = 1.5
MAX_GENERIC = 10
radius_mode = 'solar'
OCTREE_CAP_SMALL = 4
OCTREE_CAP_MEDIUM = 32
OCTREE_CAP_LARGE = 64
OCTREE_CAP_HUGE = 128
PLANETS = [(1.989e30, (255, 255, 0)),(3.285e23, (169, 169, 169)),(4.867e24, (255, 239, 213)),(5.972e24, (0, 128, 0)),(6.390e23, (255, 0, 0)),(1.898e27, (255, 165, 0)),(5.683e26, (210, 180, 140)),(8.681e25, (173, 216, 230)),(1.024e26, (0, 0, 180)),(1.309e22, (192, 192, 192))]

# ============================================================================
# Particle Class
# ============================================================================
class Body:
    """Represents a single particle in the N-body system."""
    __slots__ = ('mass', 'position', 'velocity', 'color', 'index', 'radius', 'name')
    def __init__(self, mass, position, velocity, color, index=None, radius=1.0, name=None):
        assert isinstance(mass, (int, float, np.number)), "mass must be numeric"
        assert mass > 0.0, "mass must be positive"
        assert hasattr(position, '__len__') and len(position) == 3, "position must be 3D"
        assert hasattr(velocity, '__len__') and len(velocity) == 3, "velocity must be 3D"
        assert isinstance(radius, (int, float)), "radius must be numeric"
        assert radius > 0.0, "radius must be positive"
        self.mass = mass
        self.position = np.array(position, dtype=np.float64)
        self.velocity = np.array(velocity, dtype=np.float64)
        self.color = color
        self.index = index
        self.radius = radius
        if name is None:
            if index is not None:
                self.name = f"Body {index}"
            else:
                self.name = "Body"
        else:
            assert isinstance(name, str), "name must be string"
            self.name = name
    def to_dict(self):
        return {
            'pos': self.position,
            'mass': self.mass,
            'index': self.index,
            'radius': self.radius
        }

# ============================================================================
# Radius Calculation
# ============================================================================
def mass_to_radius(particle_mass):
    """Convert particle mass to visual radius with bounds checking."""
    assert isinstance(particle_mass, (int, float, np.number)), "particle_mass must be numeric"
    assert particle_mass >= 0.0, "particle_mass must be non-negative"
    if particle_mass <= 0.0:
        return 1
    logarithmic_mass = float(np.log10(particle_mass))
    if radius_mode == 'solar':
        radius_value = int(ALPHA_SOLAR * (logarithmic_mass - BETA_SOLAR))
        clamped_radius = max(MIN_SOLAR, min(MAX_SOLAR, radius_value))
        assert MIN_SOLAR <= clamped_radius <= MAX_SOLAR, f"radius out of solar bounds: {clamped_radius}"
        return clamped_radius
    else:
        radius_value = int(ALPHA_GENERIC * (logarithmic_mass - BETA_GENERIC))
        clamped_radius = max(MIN_GENERIC, min(MAX_GENERIC, radius_value))
        assert MIN_GENERIC <= clamped_radius <= MAX_GENERIC, f"radius out of generic bounds: {clamped_radius}"
        return clamped_radius

# ============================================================================
# Unit Vector Generation
# ============================================================================
def random_unit_vector_3d():
    """Generate random unit vector in 3D using spherical coordinates."""
    UNIFORM_RANDOM_LOWER = 2.0 * np.random.rand() - 1.0
    UNIFORM_RANDOM_LOWER = np.clip(UNIFORM_RANDOM_LOWER, -0.9999, 0.9999)
    theta_angle = np.arccos(UNIFORM_RANDOM_LOWER)
    assert -np.pi <= theta_angle <= np.pi, f"theta out of range: {theta_angle}"
    phi_angle = 2.0 * np.pi * np.random.rand()
    assert 0.0 <= phi_angle <= 2.0 * np.pi, f"phi out of range: {phi_angle}"
    sine_theta = np.sin(theta_angle)
    cosine_theta = np.cos(theta_angle)
    sine_phi = np.sin(phi_angle)
    cosine_phi = np.cos(phi_angle)
    result_vector = np.array([
        sine_theta * cosine_phi,
        sine_theta * sine_phi,
        cosine_theta
    ], dtype=np.float64)
    result_magnitude = np.linalg.norm(result_vector)
    assert abs(result_magnitude - 1.0) < 1e-6, f"unit vector not normalized: {result_magnitude}"
    return result_vector

# ============================================================================
# Scenario Generation
# ============================================================================
def generate_solar_system_3d():
    """Generate 3D solar system with Sun and 9 planets."""
    bodies = []
    PLANET_COUNT = len(PLANETS)
    assert PLANET_COUNT == 10, f"Expected 10 planets, got {PLANET_COUNT}"
    SEMI_MAJOR_AXIS_BASE = 50
    SEMI_MAJOR_AXIS_SCALE = 5
    ECCENTRICITY_MAX = 0.1
    INCLINATION_MAX = 0.15
    semi_major_axes = SEMI_MAJOR_AXIS_BASE + (np.arange(1, PLANET_COUNT) ** 2 * SEMI_MAJOR_AXIS_SCALE)
    eccentricity_values = np.random.rand(PLANET_COUNT - 1) * ECCENTRICITY_MAX
    initial_angle_values = np.random.rand(PLANET_COUNT - 1) * 2.0 * np.pi
    inclination_values = np.random.rand(PLANET_COUNT - 1) * INCLINATION_MAX
    x_position = WIDTH / 2.0 + semi_major_axes * (np.cos(initial_angle_values) - eccentricity_values)
    y_position = HEIGHT / 2.0 + semi_major_axes * np.sqrt(1.0 - eccentricity_values ** 2) * np.sin(initial_angle_values)
    z_position = semi_major_axes * np.sin(initial_angle_values) * inclination_values
    for planet_index in range(PLANET_COUNT):
        assert 0 <= planet_index < PLANET_COUNT, f"planet_index out of range: {planet_index}"
        planetary_mass, planet_color = PLANETS[planet_index]
        if planet_index == 0:
            position = [WIDTH / 2.0, HEIGHT / 2.0, 0.0]
            velocity = [0.0, 0.0, 0.0]
        else:
            array_idx = planet_index - 1
            assert 0 <= array_idx < len(semi_major_axes), f"array_idx out of bounds: {array_idx}"
            position = [
                float(x_position[array_idx]),
                float(y_position[array_idx]),
                float(z_position[array_idx])
            ]
            orbital_speed = np.sqrt(
                G * PLANETS[0][0] * SCALE * (1.0 + eccentricity_values[array_idx]) /
                semi_major_axes[array_idx]
            )
            assert orbital_speed > 0.0, f"orbital_speed invalid: {orbital_speed}"
            velocity = [
                -float(orbital_speed * np.sin(initial_angle_values[array_idx])),
                float(orbital_speed * np.cos(initial_angle_values[array_idx])),
                0.0
            ]
        scaled_mass = float(planetary_mass * SCALE)
        assert scaled_mass > 0.0, f"scaled_mass invalid: {scaled_mass}"
        calculated_radius = mass_to_radius(scaled_mass)
        new_body = Body(
            scaled_mass,
            position,
            velocity,
            planet_color,
            index=planet_index,
            radius=calculated_radius
        )
        bodies.append(new_body)
    assert len(bodies) == PLANET_COUNT, f"body count mismatch: {len(bodies)} vs {PLANET_COUNT}"
    return bodies

def generate_galaxy_collision_3d(particle_count=50000, seed=None):
    """Generate two colliding spiral galaxy-like systems."""
    assert isinstance(particle_count, int), "particle_count must be integer"
    assert particle_count > 0, "particle_count must be positive"
    if seed is not None:
        assert isinstance(seed, (int, type(None))), "seed must be integer or None"
        np.random.seed(seed)
    bodies = []
    PARTICLES_PER_GALAXY = particle_count // 2
    assert PARTICLES_PER_GALAXY > 0, "particles_per_galaxy must be positive"
    MAX_GALAXY_RADIUS = 40.0
    GALAXY_SEPARATION = 60.0
    Z_NOISE_SCALE = 0.1
    Y_NOISE_SCALE = 0.3
    ORBITAL_SPEED_SCALE = 0.5
    GALAXY_VELOCITY_X = 10.0
    radii_1 = np.random.uniform(0.0, MAX_GALAXY_RADIUS, PARTICLES_PER_GALAXY)
    angles_1 = np.random.uniform(0.0, 2.0 * np.pi, PARTICLES_PER_GALAXY)
    z_1 = radii_1 * np.sin(angles_1) * np.random.uniform(-Z_NOISE_SCALE, Z_NOISE_SCALE, PARTICLES_PER_GALAXY)
    x_1 = -GALAXY_SEPARATION + radii_1 * np.cos(angles_1)
    y_1 = radii_1 * np.sin(angles_1) * np.random.uniform(-Y_NOISE_SCALE, Y_NOISE_SCALE, PARTICLES_PER_GALAXY)
    orbital_speed_1 = np.sqrt(G * (PARTICLES_PER_GALAXY / particle_count) * 1e24 / (radii_1 + 1.0))
    vel_x_1 = GALAXY_VELOCITY_X + ORBITAL_SPEED_SCALE * np.sin(angles_1) * orbital_speed_1
    vel_y_1 = ORBITAL_SPEED_SCALE * np.cos(angles_1) * orbital_speed_1
    vel_z_1 = np.zeros(PARTICLES_PER_GALAXY)
    masses_1 = np.ones(PARTICLES_PER_GALAXY) * 1e23 * SCALE
    colors_1 = np.tile([100, 150, 255], (PARTICLES_PER_GALAXY, 1))
    radii_2 = np.random.uniform(0.0, MAX_GALAXY_RADIUS, PARTICLES_PER_GALAXY)
    angles_2 = np.random.uniform(0.0, 2.0 * np.pi, PARTICLES_PER_GALAXY)
    z_2 = radii_2 * np.sin(angles_2) * np.random.uniform(-Z_NOISE_SCALE, Z_NOISE_SCALE, PARTICLES_PER_GALAXY)
    x_2 = GALAXY_SEPARATION + radii_2 * np.cos(angles_2)
    y_2 = radii_2 * np.sin(angles_2) * np.random.uniform(-Y_NOISE_SCALE, Y_NOISE_SCALE, PARTICLES_PER_GALAXY)
    orbital_speed_2 = np.sqrt(G * (PARTICLES_PER_GALAXY / particle_count) * 1e24 / (radii_2 + 1.0))
    vel_x_2 = -GALAXY_VELOCITY_X - ORBITAL_SPEED_SCALE * np.sin(angles_2) * orbital_speed_2
    vel_y_2 = -ORBITAL_SPEED_SCALE * np.cos(angles_2) * orbital_speed_2
    vel_z_2 = np.zeros(PARTICLES_PER_GALAXY)
    masses_2 = np.ones(PARTICLES_PER_GALAXY) * 1e23 * SCALE
    colors_2 = np.tile([255, 150, 100], (PARTICLES_PER_GALAXY, 1))
    for loop_idx in range(PARTICLES_PER_GALAXY):
        assert 0 <= loop_idx < PARTICLES_PER_GALAXY, f"loop_idx out of bounds: {loop_idx}"
        body1 = Body(
            float(masses_1[loop_idx]),
            [float(x_1[loop_idx]), float(y_1[loop_idx]), float(z_1[loop_idx])],
            [float(vel_x_1[loop_idx]), float(vel_y_1[loop_idx]), float(vel_z_1[loop_idx])],
            tuple(colors_1[loop_idx]),
            index=loop_idx,
            radius=mass_to_radius(float(masses_1[loop_idx]))
        )
        bodies.append(body1)
        body2 = Body(
            float(masses_2[loop_idx]),
            [float(x_2[loop_idx]), float(y_2[loop_idx]), float(z_2[loop_idx])],
            [float(vel_x_2[loop_idx]), float(vel_y_2[loop_idx]), float(vel_z_2[loop_idx])],
            tuple(colors_2[loop_idx]),
            index=PARTICLES_PER_GALAXY + loop_idx,
            radius=mass_to_radius(float(masses_2[loop_idx]))
        )
        bodies.append(body2)
    assert len(bodies) == particle_count, f"body count mismatch: {len(bodies)} vs {particle_count}"
    return bodies

def _compute_cloud_velocities_with_rotation(positions, particle_count, velocity_magnitude):
    """Compute velocities for cloud particles with tangential rotation."""
    assert positions is not None, "positions cannot be None"
    assert particle_count > 0, "particle_count must be positive"
    assert velocity_magnitude >= 0.0, "velocity_magnitude must be non-negative"
    assert positions.shape[0] == particle_count, "position count mismatch"
    if velocity_magnitude > 0.0:
        radial_norms = np.linalg.norm(positions, axis=1, keepdims=True)
        radial_norms[radial_norms < 1e-9] = 1.0
        Z_AXIS = np.array([0.0, 0.0, 1.0])
        tangent_directions = np.cross(positions / radial_norms, np.tile(Z_AXIS, (particle_count, 1)))
        tangent_norms = np.linalg.norm(tangent_directions, axis=1, keepdims=True)
        tangent_norms[tangent_norms < 1e-9] = 1.0
        tangent_directions /= tangent_norms
        random_scale = np.random.rand(particle_count, 1)
        velocities = tangent_directions * random_scale * velocity_magnitude
    else:
        velocities = np.array([
            random_unit_vector_3d() * np.random.rand()
            for _ in range(particle_count)
        ])
    assert velocities.shape[0] == particle_count, "velocity count mismatch"
    return velocities

def generate_mass_cloud_3d(particle_count, mass_range, velocity_magnitude,volume_bounds=(1, 1, 1), seed=None):
    """Generate random N-body particle cloud in 3D with isotropic distribution."""
    assert isinstance(particle_count, int), "particle_count must be integer"
    assert particle_count > 0, "particle_count must be positive"
    assert len(mass_range) == 2, "mass_range must have 2 elements"
    assert mass_range[0] > 0.0, "mass_range[0] must be positive"
    assert mass_range[1] > mass_range[0], "mass_range[1] must be > mass_range[0]"
    assert velocity_magnitude >= 0.0, "velocity_magnitude must be non-negative"
    assert len(volume_bounds) == 3, "volume_bounds must have 3 elements"
    if seed is not None:
        np.random.seed(seed)
    width, height, depth = volume_bounds
    assert width > 0.0 and height > 0.0 and depth > 0.0, "volume_bounds must be positive"
    SPHERE_VOLUME_COEFFICIENT = 4.0 * np.pi / 3.0
    generation_radius = (width * height * depth / SPHERE_VOLUME_COEFFICIENT) ** (1.0 / 3.0)
    particle_masses = mass_range[0] + (mass_range[1] - mass_range[0]) * np.random.beta(0.01, 10.0, particle_count)
    radial_distances = np.cbrt(np.random.uniform(0.0, 1.0, particle_count)) * generation_radius
    theta_angles = np.arccos(2.0 * np.random.uniform(0.0, 1.0, particle_count) - 1.0)
    phi_angles = np.random.uniform(0.0, 2.0 * np.pi, particle_count)
    x_pos = radial_distances * np.sin(theta_angles) * np.cos(phi_angles)
    y_pos = radial_distances * np.sin(theta_angles) * np.sin(phi_angles)
    z_pos = radial_distances * np.cos(theta_angles)
    positions = np.column_stack([x_pos, y_pos, z_pos])
    assert positions.shape[0] == particle_count, "position count mismatch"
    scaled_masses = particle_masses * SCALE
    assert scaled_masses.shape[0] == particle_count, "mass count mismatch"
    velocities = _compute_cloud_velocities_with_rotation(positions, particle_count, velocity_magnitude)
    bodies = [
        Body(
            float(scaled_masses[loop_idx]),
            positions[loop_idx],
            velocities[loop_idx],
            tuple(np.random.randint(50, 255, 3)),
            index=loop_idx,
            radius=mass_to_radius(float(scaled_masses[loop_idx]))
        )
        for loop_idx in range(particle_count)
    ]
    assert len(bodies) == particle_count, f"body count mismatch: {len(bodies)} vs {particle_count}"
    return bodies

def select_octree_capacity_based_on_body_count(body_count):
    """Heuristically select octree node capacity based on particle count."""
    assert isinstance(body_count, int), "body_count must be integer"
    assert body_count > 0, "body_count must be positive"
    CAPACITY_BOUNDARY_SMALL = 500
    CAPACITY_BOUNDARY_MEDIUM = 3000
    CAPACITY_BOUNDARY_LARGE = 15000
    if body_count < CAPACITY_BOUNDARY_SMALL:
        return OCTREE_CAP_SMALL
    elif body_count < CAPACITY_BOUNDARY_MEDIUM:
        return OCTREE_CAP_MEDIUM
    elif body_count < CAPACITY_BOUNDARY_LARGE:
        return OCTREE_CAP_LARGE
    else:
        return OCTREE_CAP_HUGE
