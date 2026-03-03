import numpy as np
G=6.67430e-11;dt=0.0001;dt_dynamic=False;dt_scale=0.1;theta=5.0;SOFTENING_SOLAR=1e-6;SOFTENING_GENERIC=10;WIDTH,HEIGHT=2000,1400;BLACK=(15,15,15);SCALE=1e-9;ALPHA_SOLAR,BETA_SOLAR,MIN_SOLAR,MAX_SOLAR=2,12.5,2,25;ALPHA_GENERIC,BETA_GENERIC,MIN_GENERIC,MAX_GENERIC=2,15,1.5,10;radius_mode='solar';QUADTREE_CAP_SMALL=4;QUADTREE_CAP_MEDIUM=32;QUADTREE_CAP_LARGE=64;QUADTREE_CAP_HUGE=128
PLANETS=[(1.989e30,(255,255,0)),(3.285e23,(169,169,169)),(4.867e24,(255,239,213)),(5.972e24,(0,128,0)),(6.390e23,(255,0,0)),(1.898e27,(255,165,0)),(5.683e26,(210,180,140)),(8.681e25,(173,216,230)),(1.024e26,(0,0,180)),(8.302e27,(128,0,128))]
class Body:
    __slots__=('mass','position','velocity','color','index','radius')
    def __init__(self,mass,position,velocity,color,index=None,radius=1.0):self.mass=mass;self.position=np.array(position,dtype=float);self.velocity=np.array(velocity,dtype=float);self.color=color;self.index=index;self.radius=radius
    def to_dict(self):return {'pos':self.position,'mass':self.mass,'index':self.index,'radius':self.radius}
def mass_to_radius(particle_mass):
    if particle_mass<=0:return 1
    logarithmic_mass=float(np.log10(particle_mass))
    if radius_mode=='solar':radius_value=int(ALPHA_SOLAR*(logarithmic_mass-BETA_SOLAR));return max(MIN_SOLAR,min(MAX_SOLAR,radius_value))
    else:radius_value=int(ALPHA_GENERIC*(logarithmic_mass-BETA_GENERIC));return max(MIN_GENERIC,min(MAX_GENERIC,radius_value))
def random_unit_vector():
    angle=np.random.rand()*2*np.pi;return np.array([np.cos(angle),np.sin(angle)],dtype=float)
def generate_solar_system():
    bodies=[];semi_major_axes=50+(np.arange(1,len(PLANETS))**2*5);eccentricity=np.random.rand(len(PLANETS)-1)*0.1;initial_angle=np.random.rand(len(PLANETS)-1)*2*np.pi;x_position=WIDTH/2+semi_major_axes*(np.cos(initial_angle)-eccentricity);y_position=HEIGHT/2+semi_major_axes*np.sqrt(1-eccentricity**2)*np.sin(initial_angle)
    for planet_index,(planetary_mass,planet_color) in enumerate(PLANETS):
        if planet_index==0:position=[WIDTH/2,HEIGHT/2];velocity=[0,0]
        else:position=[x_position[planet_index-1],y_position[planet_index-1]];orbital_speed=np.sqrt(G*PLANETS[0][0]*SCALE*(1+eccentricity[planet_index-1])/semi_major_axes[planet_index-1]);velocity=[-orbital_speed*np.sin(initial_angle[planet_index-1]),orbital_speed*np.cos(initial_angle[planet_index-1])]
        scaled_mass=planetary_mass*SCALE;bodies.append(Body(scaled_mass,position,velocity,planet_color,index=planet_index,radius=mass_to_radius(scaled_mass)))
    return bodies
def generate_mass_cloud(particle_count,mass_range,velocity_magnitude,area_bounds=(1,1),seed=None):
    if seed is not None:np.random.seed(seed)
    width,height=area_bounds;generation_radius=np.sqrt(width*height/np.pi);particle_masses=mass_range[0]+(mass_range[1]-mass_range[0])*np.random.beta(0.01,10.0,particle_count);radial_distances=np.sqrt(np.random.uniform(0,1,particle_count))*generation_radius;azimuth_angles=np.random.uniform(0,2*np.pi,particle_count);positions=np.column_stack([radial_distances*np.cos(azimuth_angles),radial_distances*np.sin(azimuth_angles)]);scaled_masses=particle_masses*SCALE;radial_norms=np.linalg.norm(positions,axis=1,keepdims=True);radial_norms[radial_norms<1e-9]=1.0;tangent_directions=np.column_stack([-positions[:,1],positions[:,0]])/radial_norms
    if velocity_magnitude>0:velocities=tangent_directions*np.random.rand(particle_count,1)*velocity_magnitude
    else:velocities=5.0*np.array([random_unit_vector()*np.random.rand() for _ in range(particle_count)])
    bodies=[Body(scaled_masses[i],positions[i],velocities[i],tuple(np.random.randint(50,255,3)),index=i,radius=mass_to_radius(scaled_masses[i])) for i in range(particle_count)]
    return bodies
