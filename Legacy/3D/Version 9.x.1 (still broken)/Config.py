import numpy as np
G=6.67430e-11;dt=1800.0;theta=5.0;DISTANCE_SCALE=1.5e11;SCALE=1.0;SOFTENING_SOLAR=1e6;SOFTENING_GENERIC=1e16;WIDTH,HEIGHT,DEPTH=2000,1400,1400;BLACK=(15,15,15);ALPHA_SOLAR,BETA_SOLAR,MIN_SOLAR,MAX_SOLAR=2,12.5,2,25;ALPHA_GENERIC,BETA_GENERIC,MIN_GENERIC,MAX_GENERIC=2,15,1.5,10;radius_mode='solar'
PLANETS=[(1.989e30,(255,255,0)),(3.285e23,(169,169,169)),(4.867e24,(255,239,213)),(5.972e24,(0,128,0)),(6.390e23,(255,0,0)),(1.898e27,(255,165,0)),(5.683e26,(210,180,140)),(8.681e25,(173,216,230)),(1.024e26,(0,0,180)),(8.302e27,(128,0,128))]
class Body:
    __slots__=('mass','position','velocity','color','index','radius')
    def __init__(self,mass,position,velocity,color,index=None,radius=1.0):self.mass=mass;self.position=np.array(position,dtype=np.float64);self.velocity=np.array(velocity,dtype=np.float64);self.color=color;self.index=index;self.radius=radius
    def to_dict(self):return {'pos':self.position,'mass':self.mass,'index':self.index,'radius':self.radius}
def mass_to_radius(particle_mass):
    if particle_mass<=0:return 1
    logarithmic_mass=float(np.log10(particle_mass));radius_value=int(ALPHA_SOLAR*(logarithmic_mass-BETA_SOLAR)) if radius_mode=='solar' else int(ALPHA_GENERIC*(logarithmic_mass-BETA_GENERIC));return max(MIN_SOLAR if radius_mode=='solar' else MIN_GENERIC,min(MAX_SOLAR if radius_mode=='solar' else MAX_GENERIC,radius_value))
def random_unit_vector():angle=np.random.rand()*2*np.pi;return np.array([np.cos(angle),np.sin(angle)],dtype=float)
def random_unit_vector_3d():phi=np.random.rand()*2*np.pi;cos_theta=2*np.random.rand()-1;sin_theta=np.sqrt(1-cos_theta**2);return np.array([sin_theta*np.cos(phi),sin_theta*np.sin(phi),cos_theta],dtype=float)
def generate_solar_system():
    bodies=[];AU=1.5e11;semi_major_axes_au=np.array([0,0.39,0.72,1.0,1.52,5.2,9.5,19.2,30.1,39.5]);eccentricity=np.random.rand(len(PLANETS)-1)*0.2;initial_angle=np.random.rand(len(PLANETS)-1)*2*np.pi
    for planet_index,(planetary_mass,planet_color) in enumerate(PLANETS):
        (position,velocity)=([0.0,0.0,0.0],[0,0,0]) if planet_index==0 else (lambda oi,ecc:([(sma:=semi_major_axes_au[planet_index]*AU)*(np.cos(oi)-ecc),sma*np.sqrt(1-ecc**2)*np.sin(oi),0.0],[(vs:=np.sqrt(G*PLANETS[0][0]/sma))*(-np.sin(oi)),vs*np.cos(oi),0]))(initial_angle[planet_index-1],eccentricity[planet_index-1])
        bodies.append(Body(planetary_mass,position,velocity,planet_color,index=planet_index,radius=mass_to_radius(planetary_mass)))
    return bodies
def generate_mass_cloud(particle_count,mass_range,velocity_magnitude,area_bounds=(1e15,1e15),seed=None):
    if seed is not None:np.random.seed(seed)
    width,height=area_bounds;generation_radius=np.sqrt(width*height/np.pi);particle_masses=mass_range[0]+(mass_range[1]-mass_range[0])*np.random.beta(0.01,10.0,particle_count);radial_distances=np.sqrt(np.random.uniform(0,1,particle_count))*generation_radius;azimuth_angles=np.random.uniform(0,2*np.pi,particle_count);z_positions=np.random.uniform(-generation_radius/3,generation_radius/3,particle_count);positions=np.column_stack([radial_distances*np.cos(azimuth_angles),radial_distances*np.sin(azimuth_angles),z_positions]);scaled_masses=particle_masses;radial_norms=np.linalg.norm(positions[:,:2],axis=1,keepdims=True);radial_norms[radial_norms<1e-9]=1.0;tangent_directions=np.column_stack([-positions[:,1],positions[:,0],np.zeros(particle_count)])/radial_norms;velocities=(tangent_directions*np.random.rand(particle_count,1)*velocity_magnitude if velocity_magnitude>0 else 5.0*np.array([random_unit_vector_3d()*np.random.rand() for _ in range(particle_count)]));velocities[:,2]+=(np.random.normal(0,velocity_magnitude*0.1,particle_count) if velocity_magnitude>0 else 0)
    bodies=[Body(scaled_masses[i],positions[i],velocities[i],tuple(np.random.randint(50,255,3)),index=i,radius=mass_to_radius(scaled_masses[i])) for i in range(particle_count)]
    return bodies
