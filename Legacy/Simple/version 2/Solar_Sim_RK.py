import pygame, numpy as np
G, WIDTH, HEIGHT, BLACK, SCALE, c = 6.67430e-11, 1000, 1000, (0, 0, 0), 1e-9, 3e8
PLANETS_DATA = [(1.989e30, (255, 255, 0)), (3.285e23, (169, 169, 169)), (4.867e24, (255, 239, 213)), (5.972e24, (0, 128, 0)), (6.39e23, (255, 0, 0)), (1.898e27, (255, 165, 0)), (5.683e26, (210, 180, 140)), (8.681e25, (173, 216, 230)), (1.024e26, (0, 0, 139)), (1.002e27, (128, 0, 128))]
class QuadTree:
    def __init__(self, boundary, capacity): self.boundary, self.capacity, self.bodies, self.divided = boundary, capacity, [], False
    def subdivide(self): x, y, w, h = self.boundary; hw, hh = w / 2, h / 2; self.nw, self.ne, self.sw, self.se = QuadTree((x,y,hw,hh),self.capacity),QuadTree((x+hw,y,hw,hh),self.capacity),QuadTree((x,y+hh,hw,h),self.capacity),QuadTree((x+hw,y+hh,w,h),self.capacity); self.divided = True
    def insert(self, body): return False if not self.contains(body) else (self.bodies.append(body) or True) if len(self.bodies) < self.capacity else (self.subdivide() if not self.divided else None) or any(qt.insert(body) for qt in [self.nw,self.ne,self.sw,self.se])
    def contains(self, body): x,y,w,h=self.boundary; bx,by=body['pos']; return x<=bx<x+w and y<=by<y+h
    def query(self,r): found=[]; [found.extend(qt.query(r)) for qt in [self.nw,self.ne,self.sw,self.se]] if self.divided else None; return found+[b for b in self.bodies if r[0]<=b['pos'][0]<r[0]+r[2] and r[1]<=b['pos'][1]<r[1]+r[3]] if self.intersects(r) else found
    def intersects(self,r): x,y,w,h=self.boundary; rx,ry,rw,rh=r; return not(rx>x+w or rx+rw<x or ry>y+h or ry+rh<y)
def equations_of_motion(positions, velocities,masses ,dt,sun_included):
    num_bodies ,qt=len(masses),QuadTree((0 ,0 ,WIDTH ,HEIGHT),4)
    [qt.insert({'pos':positions[i],'mass':masses[i],'index':i}) for i in range(num_bodies)]
    def compute_accelerations_and_forces(positions ,velocities):
        accelerations ,forces=np.zeros_like(velocities),np.zeros_like(velocities)
        for i in range(1,num_bodies):
            bodies_in_range=qt.query((positions[i][0]-WIDTH/2 ,positions[i][1]-HEIGHT/2 ,WIDTH ,HEIGHT))
            for body in bodies_in_range:
                j=body['index']
                if j!=i:
                    r_ij=positions[i]-positions[j]
                    r_ij_norm=np.linalg.norm(r_ij)
                    force_ij=-G*masses[i]*masses[j]/r_ij_norm**3*r_ij
                    gamma_i=1/np.sqrt(1-(velocities[i]/c)**2)
                    accelerations[i]+=force_ij/(masses[i]*gamma_i)
                    if j!=0: forces[i]+=force_ij
        return accelerations ,forces
    k1_a ,forces=compute_accelerations_and_forces(positions ,velocities)
    k1_v ,k1_p=k1_a*dt ,velocities*dt
    k2_a ,_=compute_accelerations_and_forces(positions+0.5*k1_p ,velocities+0.5*k1_v)
    k2_v ,k2_p=k2_a*dt ,(velocities+0.5*k1_v)*dt
    k3_a ,_=compute_accelerations_and_forces(positions+0.5*k2_p ,velocities+0.5*k2_v)
    k3_v ,k3_p=k3_a*dt ,(velocities+0.5*k2_v)*dt
    k4_a ,_=compute_accelerations_and_forces(positions+k3_p ,velocities+k3_v)
    k4_v ,k4_p=k4_a*dt ,(velocities+k3_v)*dt
    velocities+=(k1_v+2*k2_v+2*k3_v+k4_v)/6.0
    positions+=(k1_p+2*k2_p+2*k3_p+k4_p)/6.0
    return(positions ,velocities)if sun_included else forces
def generate_solar_system():
    positions ,velocities,masses=np.array([[WIDTH/2 ,HEIGHT/2]]),np.array([[0 ,0]]),np.array([1.989e30*SCALE])
    for i,(mass,color)in enumerate(PLANETS_DATA[1:]): r ,theta=20+((i+1)*(i+1)*2*np.pi),np.random.rand()*2*np.pi; x,y=WIDTH/2+r*np.cos(theta),HEIGHT/2+r*np.sin(theta); v=np.sqrt(G*masses[0]/r); positions ,velocities,masses=np.vstack([positions ,[x,y]]),np.vstack([velocities ,[-v*np.sin(theta),v*np.cos(theta)]]),np.append(masses,mass*SCALE)
    return positions ,velocities,masses,[color for _,color in PLANETS_DATA]
positions, velocities, masses, colors = generate_solar_system()
pygame.init();
dt, screen, clock, trail_positions, step_counter, running = 0.0001 ,pygame.display.set_mode((WIDTH ,HEIGHT)),pygame.time.Clock(),{i:[]for i in range(1,len(positions))}, 0 ,True 
while running:
    for event in pygame.event.get():
        if event.type==pygame.QUIT: running=False
        if event.type==pygame.KEYDOWN:
            if event.key==pygame.K_UP: dt+=0.00001
            elif event.key==pygame.K_DOWN: dt-=0.00001
    screen.fill(BLACK); positions ,velocities=equations_of_motion(positions ,velocities,masses ,dt ,True); forces_without_sun=equations_of_motion(positions ,velocities,masses ,dt ,False)
    for i,pos in enumerate(positions):
        if np.isnan(pos).any()or not(0<=pos[0]<WIDTH and 0<=pos[1]<HEIGHT): continue
        if i>0 and step_counter%5==0:
            if len(trail_positions[i])<100: trail_positions[i].append(pos.copy())
            else: trail_positions[i].pop(0); trail_positions[i].append(pos.copy())
        force=forces_without_sun[i]/masses[i]; force_magnitude=np.linalg.norm(force)
        if force_magnitude>1: end_pos=pos+(force/200); pygame.draw.line(screen,(255,255,255),pos.astype(int),end_pos.astype(int),2)
        pygame.draw.circle(screen,colors[i],pos.astype(int),int(np.log10(masses[i]*SCALE)))
    [(pygame.draw.circle(screen,colors[i],trail_pos.astype(int),1)) for i in trail_positions for trail_pos in trail_positions[i]]
    pygame.display.flip(); clock.tick(60); step_counter+=1
pygame.quit()