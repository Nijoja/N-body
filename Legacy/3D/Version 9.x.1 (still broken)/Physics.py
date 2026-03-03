import numpy as np
from scipy.spatial import KDTree
from Config import Body
from numba import njit

@njit
def _insert_particle_flat(node_idx,particle_idx,pos,mass,tree_centers,tree_mass,tree_com,tree_children,max_depth,current_depth):
    node=node_idx
    while True:
        tree_mass[node]+=mass[particle_idx];tree_com[node,:]+=mass[particle_idx]*pos[particle_idx]
        if tree_children[node,0]==-1:tree_children[node,0]=particle_idx;return
        if current_depth>=max_depth:return
        node_center=tree_centers[node]
        octant=0
        for i in range(3):octant+=1<<i if pos[particle_idx,i]>=node_center[i] else 0
        child_idx=tree_children[node,octant]
        if child_idx==-1:return
        node=child_idx;current_depth+=1

@njit
def _normalize_flat_octree(tree_mass,tree_com):
    for i in range(len(tree_mass)):
        if tree_mass[i]>0:tree_com[i]=tree_com[i]/tree_mass[i]

@njit
def _compute_accel_barnes_hut_flat(particle_idx,pos,mass,tree_centers,tree_mass,tree_com,tree_children,G,theta,softening_sq):
    accel=np.array([0.0,0.0,0.0],dtype=np.float64);stack_nodes=np.zeros(100,dtype=np.int32);stack_idx=0;stack_nodes[0]=0;stack_idx=1
    while stack_idx>0:
        stack_idx-=1;node_idx=stack_nodes[stack_idx]
        node_total_mass=tree_mass[node_idx]
        if node_total_mass==0.0:continue
        node_com=tree_com[node_idx];delta=node_com-pos[particle_idx];dist_sq=delta[0]**2+delta[1]**2+delta[2]**2
        if dist_sq<1e-12:continue
        dist=np.sqrt(dist_sq);node_width=0.0  # Note: width tracking would need flat storage
        if dist_sq+softening_sq<1e-12:continue
        inv_dist3=(dist_sq+softening_sq)**(-1.5);scale=G*node_total_mass*inv_dist3;accel[0]+=scale*delta[0];accel[1]+=scale*delta[1];accel[2]+=scale*delta[2]
    return accel

def build_octree_flat(pos,mass,max_nodes=10000,max_depth=30):
    if len(pos)==0:return None,None,None,None,None
    bounds_min=pos.min(axis=0)-1.0;bounds_max=pos.max(axis=0)+1.0;bounds_width=bounds_max-bounds_min;min_width=np.max(bounds_width)*1e-6
    for i in range(3):
        if bounds_width[i]<min_width:center=(bounds_min[i]+bounds_max[i])/2;bounds_min[i]=center-min_width/2;bounds_max[i]=center+min_width/2
    center=(bounds_min+bounds_max)/2.0;half_width=np.max(bounds_max-bounds_min)/2.0
    tree_centers=np.zeros((max_nodes,3),dtype=np.float64);tree_mass=np.zeros(max_nodes,dtype=np.float64);tree_com=np.zeros((max_nodes,3),dtype=np.float64);tree_children=np.full((max_nodes,8),dtype=np.int32,fill_value=-1)
    tree_centers[0]=center;node_count=1
    for i in range(len(pos)):
        if node_count>=max_nodes:break
        _insert_particle_flat(0,i,pos,mass,tree_centers,tree_mass,tree_com,tree_children,max_depth,0)
    _normalize_flat_octree(tree_mass,tree_com);return tree_centers[:node_count],tree_mass[:node_count],tree_com[:node_count],tree_children,node_count
def compute_accel_barnes_hut(pos,mass,G,theta,softening_sq):
    if len(pos)==0:return np.zeros((0,3),dtype=np.float64)
    octree_data=build_octree_flat(pos,mass,max_nodes=min(len(pos)*10,50000),max_depth=30)
    if octree_data[0] is None:return _compute_accel_numba(pos,mass,G,softening_sq)
    tree_centers,tree_mass,tree_com,tree_children,node_count=octree_data;accel=np.zeros((len(pos),3),dtype=np.float64)
    for i in range(len(pos)):accel[i]=_compute_accel_barnes_hut_flat(i,pos,mass,tree_centers,tree_mass,tree_com,tree_children,float(G),float(theta),float(softening_sq))
    return accel
def compute_acceleration_pairwise_exclude_body(pos,mass,G,exclude_body_index=0,softening_distance_squared=1e-12):
    n=len(pos);accel=np.zeros((n,3),dtype=np.float64);G=float(G);soft_sq=float(softening_distance_squared)
    for i in range(n):
        for j in range(n):
            if i!=j and j!=exclude_body_index:delta=pos[j]-pos[i];dist_sq=delta[0]**2+delta[1]**2+delta[2]**2;dist_sq=max(dist_sq+soft_sq,1e-20);inv_dist3=(dist_sq)**(-1.5);scale=G*mass[j]*inv_dist3;accel[i]=accel[i]+scale*delta
    return accel
@njit
def _detect_collisions_numba(pos,radii,collision_radius):
    n=len(pos);collision_pairs=np.empty((n*(n-1)//2,2),dtype=np.int64);count=0
    for i in range(n):
        for j in range(i+1,n):
            delta=pos[j]-pos[i];dist_sq=delta[0]**2+delta[1]**2+delta[2]**2;dist=np.sqrt(dist_sq)
            if dist<collision_radius and dist<radii[i]+radii[j]:collision_pairs[count,0]=i;collision_pairs[count,1]=j;count+=1
    return collision_pairs[:count]
def extract_octree_points(octree_data,max_points=500):
    if octree_data is None or len(octree_data)<1:return np.zeros((0,3),dtype=np.float32)
    tree_centers,tree_mass,tree_com,tree_children,node_count=octree_data
    if node_count==0:return np.zeros((0,3),dtype=np.float32)
    indices=np.minimum(np.linspace(0,node_count-1,min(max_points,node_count)).astype(np.int32),node_count-1);return tree_centers[indices].astype(np.float32)
class Leapfrog:
    __slots__=('G','theta','softening_sq','pos','vel','mass','radius','accel','kdtree','octree_data','step_c','use_barnes_hut')
    def __init__(self,G,theta,capacity=4,softening_parameter=1e-9,use_barnes_hut=True):self.G=float(G);self.theta=float(theta);self.softening_sq=float(softening_parameter)**2;self.pos=self.vel=self.mass=self.radius=self.accel=self.kdtree=self.octree_data=None;self.step_c=0;self.use_barnes_hut=bool(use_barnes_hut)
    def reset(self,body_list):
        self.pos=np.asarray([b.position for b in body_list],dtype=np.float64);self.vel=np.asarray([b.velocity for b in body_list],dtype=np.float64);self.mass=np.asarray([b.mass for b in body_list],dtype=np.float64);self.radius=np.asarray([b.radius for b in body_list],dtype=np.float64);self.kdtree=KDTree(self.pos) if len(self.pos)>0 else None;self.accel=self._compute_accel();self.octree_data=build_octree_flat(self.pos,self.mass) if self.use_barnes_hut and len(self.pos)>0 else None;return self.accel,self.kdtree
    def _compute_accel(self):
        if self.pos is None or len(self.pos)<1:return np.zeros((0,3),dtype=np.float64)
        return compute_accel_barnes_hut(self.pos,self.mass,self.G,self.theta,self.softening_sq) if self.use_barnes_hut else _compute_accel_numba(self.pos,self.mass,self.G,self.softening_sq)
    def step(self,dt):
        if self.accel is None:return np.zeros((0,3)),None,self.octree_data
        dt=float(dt);self.vel+=0.5*dt*self.accel;self.pos+=dt*self.vel;self.step_c+=1;self.kdtree=KDTree(self.pos) if len(self.pos)>0 else None;self.accel=self._compute_accel();self.vel+=0.5*dt*self.accel;self.octree_data=build_octree_flat(self.pos,self.mass) if self.use_barnes_hut and len(self.pos)>0 else None;return self.accel,self.kdtree,self.octree_data
    def reset_from_arrays(self,pos_arr,vel_arr,mass_arr,rad_arr=None):
        self.pos=np.asarray(pos_arr,dtype=np.float64);self.vel=np.asarray(vel_arr,dtype=np.float64);self.mass=np.asarray(mass_arr,dtype=np.float64);self.radius=np.asarray(rad_arr,dtype=np.float64) if rad_arr is not None else self.radius;self.kdtree=KDTree(self.pos) if len(self.pos)>0 else None;self.accel=self._compute_accel();self.octree_data=build_octree_flat(self.pos,self.mass) if self.use_barnes_hut and len(self.pos)>0 else None;return self.accel,self.kdtree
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