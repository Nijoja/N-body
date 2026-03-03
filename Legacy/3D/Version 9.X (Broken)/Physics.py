import numpy as np
from scipy.spatial import KDTree
from Config import Body
from numba import njit
class OctreeNode:
    __slots__=('center','half_width','total_mass','center_of_mass','children','particle_idx','depth')
    def __init__(self,center,half_width,depth=0):self.center=np.array(center,dtype=np.float64);self.half_width=float(half_width);self.total_mass=0.0;self.center_of_mass=np.array([0.0,0.0,0.0],dtype=np.float64);self.children=[None]*8;self.particle_idx=-1;self.depth=int(depth)
    def is_leaf(self):return self.particle_idx>=0 or all(c is None for c in self.children)
    def get_octant(self,pos):octant=0;octant+=1 if pos[0]>=self.center[0]else 0;octant+=2 if pos[1]>=self.center[1]else 0;octant+=4 if pos[2]>=self.center[2]else 0;return octant
    def get_child_center(self,octant):hw=self.half_width/2;offsets=[[-hw,-hw,-hw],[hw,-hw,-hw],[-hw,hw,-hw],[hw,hw,-hw],[-hw,-hw,hw],[hw,-hw,hw],[-hw,hw,hw],[hw,hw,hw]];return self.center+np.array(offsets[octant],dtype=np.float64)
def build_octree(pos,mass,bounds_min=None,bounds_max=None,max_depth=30):
    if len(pos)==0:return None
    if bounds_min is None:bounds_min=pos.min(axis=0)-1.0
    if bounds_max is None:bounds_max=pos.max(axis=0)+1.0
    bounds_width=bounds_max-bounds_min;min_width=np.max(bounds_width)*1e-6
    for i in range(3):
        if bounds_width[i]<min_width:center=(bounds_min[i]+bounds_max[i])/2;bounds_min[i]=center-min_width/2;bounds_max[i]=center+min_width/2
    center=(bounds_min+bounds_max)/2.0;half_width=np.max(bounds_max-bounds_min)/2.0;root=OctreeNode(center,half_width,depth=0)
    for i in range(len(pos)):_insert_particle(root,i,pos,mass,max_depth=max_depth)
    _normalize_octree_com(root);return root
def _insert_particle(node,particle_idx,pos,mass,max_depth=30):
    node.total_mass+=mass[particle_idx];node.center_of_mass+=mass[particle_idx]*pos[particle_idx]
    if node.is_leaf():
        if node.particle_idx==-1:node.particle_idx=particle_idx;return
        if node.depth>=max_depth or node.half_width<1e-10:node.particle_idx=-2;return
        old_idx=node.particle_idx;node.particle_idx=-2;octant_old=node.get_octant(pos[old_idx]);octant_new=node.get_octant(pos[particle_idx])
        for octant in[octant_old,octant_new]:
            if node.children[octant]is None:node.children[octant]=OctreeNode(node.get_child_center(octant),node.half_width/2,depth=node.depth+1)
        _insert_particle(node.children[octant_old],old_idx,pos,mass,max_depth=max_depth);_insert_particle(node.children[octant_new],particle_idx,pos,mass,max_depth=max_depth)
    else:
        octant=node.get_octant(pos[particle_idx])
        if node.children[octant]is None:node.children[octant]=OctreeNode(node.get_child_center(octant),node.half_width/2,depth=node.depth+1)
        _insert_particle(node.children[octant],particle_idx,pos,mass,max_depth=max_depth)
def _normalize_octree_com(node):
    if node is None:return
    if node.total_mass>0:node.center_of_mass=node.center_of_mass/node.total_mass
    for child in node.children:
        if child is not None:_normalize_octree_com(child)
def extract_octree_points(node,max_points=500):
    points=[]
    def traverse(n):
        if len(points)<max_points:points.append(n.center);[traverse(child)for child in n.children if child is not None]
    if node is not None:traverse(node)
    if len(points)>max_points:indices=np.random.choice(len(points),max_points,replace=False);points=[points[i]for i in indices]
    return np.array(points,dtype=np.float32)if points else np.zeros((0,3),dtype=np.float32)
def _compute_accel_barnes_hut(particle_idx,pos,mass,node,G,theta,softening_sq):
    accel=np.array([0.0,0.0,0.0],dtype=np.float64)
    if node is None or node.total_mass==0.0:return accel
    delta=node.center_of_mass-pos[particle_idx];dist_sq=delta[0]**2+delta[1]**2+delta[2]**2
    if node.is_leaf():
        node_mass_excluding_self=node.total_mass-mass[particle_idx]
        if dist_sq<1e-12:
            if node_mass_excluding_self>0:com_excluding_self=(node.center_of_mass*node.total_mass-pos[particle_idx]*mass[particle_idx])/node_mass_excluding_self;delta=com_excluding_self-pos[particle_idx];dist_sq=delta[0]**2+delta[1]**2+delta[2]**2
            else:return accel
            if dist_sq<1e-12:return accel
        inv_dist3=(dist_sq+softening_sq)**(-1.5);scale=G*node_mass_excluding_self*inv_dist3;accel[0]=scale*delta[0];accel[1]=scale*delta[1];accel[2]=scale*delta[2]
    else:
        if dist_sq<1e-12:return accel
        dist=np.sqrt(dist_sq);width=2*node.half_width
        if width/(dist+1e-10)<theta:inv_dist3=(dist_sq+softening_sq)**(-1.5);scale=G*node.total_mass*inv_dist3;accel[0]=scale*delta[0];accel[1]=scale*delta[1];accel[2]=scale*delta[2]
        else:
            for child in node.children:
                if child is not None:accel+=_compute_accel_barnes_hut(particle_idx,pos,mass,child,G,theta,softening_sq)
    return accel
def compute_accel_barnes_hut(pos,mass,G,theta,softening_sq):
    if len(pos)==0:return np.zeros((0,3),dtype=np.float64)
    root=build_octree(pos,mass,max_depth=30);accel=np.zeros((len(pos),3),dtype=np.float64)
    for i in range(len(pos)):accel[i]=_compute_accel_barnes_hut(i,pos,mass,root,float(G),float(theta),float(softening_sq))
    return accel
def compute_acceleration_pairwise_exclude_body(pos,mass,G,exclude_body_index=0,softening_distance_squared=1e-12):
    n=len(pos);accel=np.zeros((n,3),dtype=np.float64);G=float(G);soft_sq=float(softening_distance_squared)
    for i in range(n):
        for j in range(n):
            if i!=j and j!=exclude_body_index:delta=pos[j]-pos[i];dist_sq=delta[0]**2+delta[1]**2+delta[2]**2;dist_sq=max(dist_sq+soft_sq,1e-20);inv_dist3=(dist_sq)**(-1.5);scale=G*mass[j]*inv_dist3;accel[i]=accel[i]+scale*delta
    return accel
def _compute_accel_numba(pos,mass,G,softening_sq):
    n=len(pos);accel=np.zeros((n,3),dtype=np.float64)
    for i in range(n):
        for j in range(n):
            if i!=j:delta=pos[j]-pos[i];dist_sq=delta[0]**2+delta[1]**2+delta[2]**2+softening_sq;inv_dist3=(dist_sq)**(-1.5);scale=G*mass[j]*inv_dist3;accel[i,0]+=scale*delta[0];accel[i,1]+=scale*delta[1];accel[i,2]+=scale*delta[2]
    return accel
@njit
def _detect_collisions_numba(pos,radii,collision_radius):
    n=len(pos);collision_pairs=np.empty((n*(n-1)//2,2),dtype=np.int64);count=0
    for i in range(n):
        for j in range(i+1,n):
            delta=pos[j]-pos[i];dist_sq=delta[0]**2+delta[1]**2+delta[2]**2;dist=np.sqrt(dist_sq)
            if dist<collision_radius and dist<radii[i]+radii[j]:collision_pairs[count,0]=i;collision_pairs[count,1]=j;count+=1
    return collision_pairs[:count]
class Leapfrog:
    __slots__=('G','theta','softening_sq','pos','vel','mass','radius','accel','kdtree','octree_root','step_c','use_barnes_hut')
    def __init__(self,G,theta,capacity=4,softening_parameter=1e-9,use_barnes_hut=True):self.G=float(G);self.theta=float(theta);self.softening_sq=float(softening_parameter)**2;self.pos=self.vel=self.mass=self.radius=self.accel=self.kdtree=self.octree_root=None;self.step_c=0;self.use_barnes_hut=bool(use_barnes_hut)
    def reset(self,body_list):
        self.pos=np.asarray([b.position for b in body_list],dtype=np.float64);self.vel=np.asarray([b.velocity for b in body_list],dtype=np.float64);self.mass=np.asarray([b.mass for b in body_list],dtype=np.float64);self.radius=np.asarray([b.radius for b in body_list],dtype=np.float64);self.kdtree=KDTree(self.pos)if len(self.pos)>0 else None;self.octree_root=build_octree(self.pos,self.mass,max_depth=30)if self.use_barnes_hut and len(self.pos)>0 else None;self.accel=self._compute_accel();return self.accel,self.kdtree
    def _compute_accel(self):
        if self.pos is None or len(self.pos)<1:return np.zeros((0,3),dtype=np.float64)
        return compute_accel_barnes_hut(self.pos,self.mass,self.G,self.theta,self.softening_sq)if self.use_barnes_hut else _compute_accel_numba(self.pos,self.mass,self.G,self.softening_sq)
    def step(self,dt):
        if self.accel is None:return np.zeros((0,3)),None,None
        dt=float(dt);self.vel+=0.5*dt*self.accel;self.pos+=dt*self.vel;self.step_c+=1;self.kdtree=KDTree(self.pos)if len(self.pos)>0 else None;self.accel=self._compute_accel();self.vel+=0.5*dt*self.accel;self.octree_root=build_octree(self.pos,self.mass,max_depth=30)if self.use_barnes_hut and len(self.pos)>0 else None;return self.accel,self.kdtree,self.octree_root
    def reset_from_arrays(self,pos_arr,vel_arr,mass_arr,rad_arr=None):
        self.pos=np.asarray(pos_arr,dtype=np.float64);self.vel=np.asarray(vel_arr,dtype=np.float64);self.mass=np.asarray(mass_arr,dtype=np.float64);self.radius=np.asarray(rad_arr,dtype=np.float64)if rad_arr is not None else self.radius;self.kdtree=KDTree(self.pos)if len(self.pos)>0 else None;self.octree_root=build_octree(self.pos,self.mass,max_depth=30)if self.use_barnes_hut and len(self.pos)>0 else None;self.accel=self._compute_accel();return self.accel,self.kdtree
    def sync_bodies(self,body_list):
        for i,b in enumerate(body_list):b.position=self.pos[i].copy();b.velocity=self.vel[i].copy();b.radius=float(self.radius[i])

def detect_collisions_using_kdtree(body_list,collision_radius=50.0):
    if len(body_list)<2:return []
    pos=np.asarray([b.position for b in body_list],dtype=np.float64);radii=np.asarray([b.radius for b in body_list],dtype=np.float64);collision_radius_f=float(collision_radius);kdtree=KDTree(pos);potential_pairs=kdtree.query_pairs(r=collision_radius_f,output_type='ndarray');collision_pairs=[]
    for i,j in potential_pairs:
        delta=pos[j]-pos[i];dist=np.sqrt(delta[0]**2+delta[1]**2+delta[2]**2)
        if dist<radii[i]+radii[j]:collision_pairs.append((int(i),int(j)))
    return collision_pairs
@njit
def _find_union_root_numba(parent,elem):
    root=elem
    while parent[root]!=root:root=parent[root]
    while parent[elem]!=root:next_elem=parent[elem];parent[elem]=root;elem=next_elem
    return root
@njit
def _union_find_numba(parent,rank,a,b):
    root_a=_find_union_root_numba(parent,a);root_b=_find_union_root_numba(parent,b)
    if root_a==root_b:return
    if rank[root_a]<rank[root_b]:root_a,root_b=root_b,root_a
    parent[root_b]=root_a;rank[root_a]+=(rank[root_a]==rank[root_b])
def find_union_root(parent,elem):return int(_find_union_root_numba(parent.copy(),int(elem)))
def union_find(parent,rank,a,b):
    parent_arr=np.array([parent[i]for i in range(len(parent))],dtype=np.int64);rank_arr=np.array([rank[i]for i in range(len(rank))],dtype=np.int64);_union_find_numba(parent_arr,rank_arr,int(a),int(b))
    for i in range(len(parent)):parent[i]=int(parent_arr[i]);rank[i]=int(rank_arr[i])
def merge_bodies(body_list,merge_idxs):masses=np.array([body_list[i].mass for i in merge_idxs]);total_m=float(masses.sum());merged_pos=sum(body_list[i].mass*body_list[i].position for i in merge_idxs)/total_m;merged_vel=sum(body_list[i].mass*body_list[i].velocity for i in merge_idxs)/total_m;merged_col=tuple(int(sum(body_list[i].color[c]*body_list[i].mass for i in merge_idxs)/total_m)for c in range(3));from Config import mass_to_radius;merged_rad=mass_to_radius(total_m);return min(merge_idxs),Body(total_m,merged_pos,merged_vel,merged_col,min(merge_idxs),merged_rad)
def process_collisions_merge_delay(body_list,collision_list,tracker,step,delay,tracked_idx):
    pairs={tuple(sorted(p))for p in collision_list}
    for p in pairs:tracker.setdefault(p,step)
    for p in list(tracker.keys()):
        if p not in pairs:tracker.pop(p)
    eligible=[p for p in pairs if step-tracker[p]>=delay]
    if not eligible:return tracked_idx
    affected={i for p in eligible for i in p};parent={i:i for i in affected};rank={i:0 for i in affected}
    for a,b in eligible:union_find(parent,rank,a,b)
    groups={find_union_root(parent,i):set()for i in affected}
    for i in affected:groups[find_union_root(parent,i)].add(i)
    mapping={i:find_union_root(parent,i)for i in affected};new_list=[];done=set()
    for i,b in enumerate(body_list):
        if i in mapping:
            root=mapping[i]
            if root not in done:_,merged_b=merge_bodies(body_list,groups[root]);new_list.append(merged_b);done.add(root)
        else:new_list.append(b)
    for idx,b in enumerate(new_list):b.index=idx
    body_list[:]=new_list;return tracked_idx if tracked_idx is None or tracked_idx not in mapping else None