import numpy as np
from Config import Body
class QuadTree:
    __slots__=('boundary','capacity','idxs','divided','total_mass','comx','comy','nw','ne','sw','se','pos_ref','rad_ref')
    def __init__(self,boundary,capacity,pos_ref=None,rad_ref=None):self.boundary=boundary;self.capacity=int(capacity);self.idxs=[];self.divided=False;self.total_mass=0.0;self.comx=0.0;self.comy=0.0;self.nw=self.ne=self.sw=self.se=None;self.pos_ref=pos_ref;self.rad_ref=rad_ref
    def reset(self,boundary,capacity,pos_ref,rad_ref):self.boundary=boundary;self.capacity=int(capacity);self.idxs=[];self.divided=False;self.total_mass=0.0;self.comx=0.0;self.comy=0.0;self.nw=self.ne=self.sw=self.se=None;self.pos_ref=pos_ref;self.rad_ref=rad_ref
    @property
    def center_of_mass(self):return(self.comx,self.comy)
    def contains_idx(self,idx,pos=None):pos=self.pos_ref if pos is None else pos;x,y,w,h=self.boundary;px,py=float(pos[idx,0]),float(pos[idx,1]);return x<=px<x+w and y<=py<y+h
    def insert(self,idx,pos,mass,node_pool=None,node_allocator=None):
        if self.pos_ref is None:self.pos_ref=pos
        if not self.contains_idx(idx,pos):return False
        stack=[(self,idx)]
        while stack:
            node,particle_idx=stack.pop();particle_mass=float(mass[particle_idx]);px,py=float(pos[particle_idx,0]),float(pos[particle_idx,1]);total_mass_before=node.total_mass;total_mass_after=total_mass_before+particle_mass
            if total_mass_after>0.0:inverse_mass=1.0/total_mass_after;node.comx=(node.comx*total_mass_before+px*particle_mass)*inverse_mass;node.comy=(node.comy*total_mass_before+py*particle_mass)*inverse_mass
            node.total_mass=total_mass_after
            if(not node.divided)and len(node.idxs)<node.capacity:node.idxs.append(particle_idx);continue
            if not node.divided:
                x,y,w,h=node.boundary;hw,hh=w/2.0,h/2.0
                if node_allocator:
                    node.nw=node_allocator((x,y,hw,hh));node.ne=node_allocator((x+hw,y,hw,hh));node.sw=node_allocator((x,y+hh,hw,hh));node.se=node_allocator((x+hw,y+hh,hw,hh))
                else:
                    node.nw=QuadTree((x,y,hw,hh),node.capacity,node.pos_ref,node.rad_ref);node.ne=QuadTree((x+hw,y,hw,hh),node.capacity,node.pos_ref,node.rad_ref);node.sw=QuadTree((x,y+hh,hw,hh),node.capacity,node.pos_ref,node.rad_ref);node.se=QuadTree((x+hw,y+hh,hw,hh),node.capacity,node.pos_ref,node.rad_ref)
                node.divided=True;old=node.idxs;node.idxs=[]
                for i in old:
                    for child in[node.nw,node.ne,node.sw,node.se]:
                        if child.contains_idx(i,pos):stack.append((child,i));break
            inserted=False
            for child in[node.nw,node.ne,node.sw,node.se]:
                if child.contains_idx(particle_idx,pos):stack.append((child,particle_idx));inserted=True;break
            if not inserted:node.idxs.append(particle_idx)
        return True
    def query(self,region):
        x,y,w,h=self.boundary;rx,ry,rw,rh=region
        if rx>x+w or rx+rw<x or ry>y+h or ry+rh<y:return[]
        pos=self.pos_ref;results=[]
        for idx in self.idxs:
            px,py=float(pos[idx,0]),float(pos[idx,1]);
            if rx<=px<rx+rw and ry<=py<ry+rh:results.append(idx)
        if self.divided:results.extend(self.nw.query(region));results.extend(self.ne.query(region));results.extend(self.sw.query(region));results.extend(self.se.query(region))
        return results
    def draw(self,screen,camera_offset,zoom):
        import pygame;x,y,w,h=self.boundary;tl=((np.array([x,y])-camera_offset)*zoom).astype(int);sz=(np.array([w,h])*zoom).astype(int);pygame.draw.rect(screen,(5,5,5),(*tl,*sz),1)
        if self.divided:self.nw.draw(screen,camera_offset,zoom);self.ne.draw(screen,camera_offset,zoom);self.sw.draw(screen,camera_offset,zoom);self.se.draw(screen,camera_offset,zoom)
def compute_bounding_box(position_array):
    minimum_corner=position_array.min(0);maximum_corner=position_array.max(0);size_value=max(maximum_corner[0]-minimum_corner[0],maximum_corner[1]-minimum_corner[1]);size_value=1.0 if size_value==0 else float(size_value);padding=0.1*size_value+1.0;total_size=size_value+2.0*padding;center=(minimum_corner+maximum_corner)/2.0
    return(float(center[0]-total_size/2.0),float(center[1]-total_size/2.0),float(total_size),float(total_size))
def build_quad_tree(position_array,mass_array,radius_array,capacity=4,boundary_region=None,node_pool=None,node_allocator=None):
    boundary_region=compute_bounding_box(position_array)if boundary_region is None else boundary_region
    while True:
        if node_allocator:quadtree_root=node_pool[0];quadtree_root.reset(boundary_region,capacity,position_array,radius_array)
        else:quadtree_root=QuadTree(boundary_region,capacity,pos_ref=position_array,rad_ref=radius_array)
        insertion_success=True
        for particle_idx in range(len(position_array)):
            if not quadtree_root.insert(particle_idx,position_array,mass_array,node_pool,node_allocator):insertion_success=False;break
        if insertion_success:return quadtree_root
        boundary_region=compute_bounding_box(position_array)
def compute_acceleration_barnes_hut(position_array,mass_array,gravitational_constant,opening_angle_criterion,quadtree_node,softening_distance_squared):
    particle_count=len(position_array);acceleration_array=np.zeros((particle_count,2),dtype=np.float64);theta_threshold=float(opening_angle_criterion);gravity_constant=float(gravitational_constant);soft2=float(softening_distance_squared);pos_data=position_array;mass_data=mass_array
    for particle_idx in range(particle_count):
        particle_x,particle_y=float(pos_data[particle_idx,0]),float(pos_data[particle_idx,1]);accel_x=accel_y=0.0;traversal_stack=[quadtree_node]
        while traversal_stack:
            current_node=traversal_stack.pop();node_total_mass=current_node.total_mass
            if node_total_mass==0.0:continue
            center_mass_x,center_mass_y=current_node.center_of_mass;distance_x=center_mass_x-particle_x;distance_y=center_mass_y-particle_y;distance_squared=distance_x*distance_x+distance_y*distance_y+soft2;distance=distance_squared**0.5;node_width=current_node.boundary[2]
            if current_node.divided:
                if node_width/distance<theta_threshold:inverse_distance_cubed=1.0/(distance_squared*distance);acceleration_scale=gravity_constant*node_total_mass*inverse_distance_cubed;accel_x+=acceleration_scale*distance_x;accel_y+=acceleration_scale*distance_y
                else:traversal_stack.append(current_node.nw);traversal_stack.append(current_node.ne);traversal_stack.append(current_node.sw);traversal_stack.append(current_node.se)
            else:
                for other_particle_idx in current_node.idxs:
                    if other_particle_idx==particle_idx:continue
                    other_x=float(pos_data[other_particle_idx,0])-particle_x;other_y=float(pos_data[other_particle_idx,1])-particle_y;other_distance_squared=other_x*other_x+other_y*other_y+soft2;other_distance=other_distance_squared**0.5;inverse_distance_cubed=1.0/(other_distance_squared*other_distance);acceleration_scale=gravity_constant*float(mass_data[other_particle_idx])*inverse_distance_cubed;accel_x+=acceleration_scale*other_x;accel_y+=acceleration_scale*other_y
        acceleration_array[particle_idx,0]=accel_x;acceleration_array[particle_idx,1]=accel_y
    return acceleration_array
def compute_acceleration_pairwise_exclude_body(position_array,mass_array,gravitational_constant,exclude_body_index=0,softening_distance_squared=1e-12):
    particle_count=len(position_array);acceleration_array=np.zeros((particle_count,2),dtype=np.float64);gravity_constant=float(gravitational_constant);soft2=float(softening_distance_squared)
    for particle_idx in range(particle_count):
        relative_positions=position_array-position_array[particle_idx];distance_squared=relative_positions[:,0]**2+relative_positions[:,1]**2;distance_squared[particle_idx]=1.0;inverse_distance_cubed=(distance_squared+soft2)**(-1.5);acceleration_scale=(gravity_constant*mass_array)[:,None]*inverse_distance_cubed[:,None];acceleration_scale[particle_idx]=0;acceleration_scale[exclude_body_index]=0;acceleration_array[particle_idx]=(acceleration_scale*relative_positions).sum(0)
    return acceleration_array
class Leapfrog:
    __slots__=('gravitational_constant','opening_angle_criterion','tree_capacity','softening_distance_squared','position_array','velocity_array','mass_array','radius_array','acceleration_array','quadtree_structure','boundary_box','step_counter','tree_node_pool','tree_node_count','max_tree_nodes')
    def __init__(self,gravitational_constant,opening_angle_criterion,capacity=4,softening_parameter=1e-9):self.gravitational_constant=float(gravitational_constant);self.opening_angle_criterion=float(opening_angle_criterion);self.tree_capacity=int(capacity);self.softening_distance_squared=float(softening_parameter)*float(softening_parameter);self.position_array=self.velocity_array=self.mass_array=self.radius_array=self.acceleration_array=self.quadtree_structure=None;self.boundary_box=None;self.step_counter=0;self.tree_node_pool=[];self.tree_node_count=0;self.max_tree_nodes=20000
    def reset_tree_pool(self):
        if not self.tree_node_pool:self.tree_node_pool=[QuadTree((0,0,1,1),self.tree_capacity)for _ in range(self.max_tree_nodes)]
        self.tree_node_count=1;self.tree_node_pool[0].reset((0,0,1,1),self.tree_capacity,None,None)
    def allocate_tree_node(self,boundary):
        if self.tree_node_count>=len(self.tree_node_pool):return QuadTree(boundary,self.tree_capacity)
        node=self.tree_node_pool[self.tree_node_count];node.reset(boundary,self.tree_capacity,None,None);self.tree_node_count+=1;return node
    def reset(self,body_list):
        self.position_array=np.asarray([body.position for body in body_list],dtype=np.float64);self.velocity_array=np.asarray([body.velocity for body in body_list],dtype=np.float64);self.mass_array=np.asarray([body.mass for body in body_list],dtype=np.float64);self.radius_array=np.asarray([body.radius for body in body_list],dtype=np.float64);self.boundary_box=compute_bounding_box(self.position_array);self.reset_tree_pool();self.quadtree_structure=build_quad_tree(self.position_array,self.mass_array,self.radius_array,self.tree_capacity,self.boundary_box,self.tree_node_pool,lambda b:self.allocate_tree_node(b));self.acceleration_array=compute_acceleration_barnes_hut(self.position_array,self.mass_array,self.gravitational_constant,self.opening_angle_criterion,self.quadtree_structure,self.softening_distance_squared)
        return self.acceleration_array,self.quadtree_structure
    def step(self,timestep_value):
        if self.acceleration_array is None or self.quadtree_structure is None:self.reset_from_arrays(self.position_array,self.velocity_array,self.mass_array,self.radius_array)
        dt=float(timestep_value);self.velocity_array+=0.5*dt*self.acceleration_array;self.position_array+=dt*self.velocity_array;self.step_counter+=1
        if self.step_counter%25==0:self.boundary_box=compute_bounding_box(self.position_array)
        self.reset_tree_pool();self.quadtree_structure=build_quad_tree(self.position_array,self.mass_array,self.radius_array,self.tree_capacity,self.boundary_box,self.tree_node_pool,lambda b:self.allocate_tree_node(b));acceleration_half_step=compute_acceleration_barnes_hut(self.position_array,self.mass_array,self.gravitational_constant,self.opening_angle_criterion,self.quadtree_structure,self.softening_distance_squared);self.velocity_array+=0.5*dt*acceleration_half_step;self.acceleration_array=acceleration_half_step
        return acceleration_half_step,self.quadtree_structure
    def reset_from_arrays(self,pos_array,vel_array,mass_array,rad_array=None):
        self.position_array=np.asarray(pos_array,dtype=np.float64);self.velocity_array=np.asarray(vel_array,dtype=np.float64);self.mass_array=np.asarray(mass_array,dtype=np.float64);self.radius_array=self.radius_array if rad_array is None else np.asarray(rad_array,dtype=np.float64);self.boundary_box=compute_bounding_box(self.position_array);self.reset_tree_pool();self.quadtree_structure=build_quad_tree(self.position_array,self.mass_array,self.radius_array,self.tree_capacity,self.boundary_box,self.tree_node_pool,lambda b:self.allocate_tree_node(b));self.acceleration_array=compute_acceleration_barnes_hut(self.position_array,self.mass_array,self.gravitational_constant,self.opening_angle_criterion,self.quadtree_structure,self.softening_distance_squared)
        return self.acceleration_array,self.quadtree_structure
    def sync_bodies(self,body_list):
        for body_idx,body_obj in enumerate(body_list):body_obj.position=self.position_array[body_idx];body_obj.velocity=self.velocity_array[body_idx];body_obj.radius=float(self.radius_array[body_idx])
def detect_collisions_using_spatial_grid(body_list,grid_cell_size):
    grid_cells={};neighbor_offsets=[(-1,-1),(-1,0),(-1,1),(0,-1),(0,0),(0,1),(1,-1),(1,0),(1,1)]
    for body_idx,body_obj in enumerate(body_list):cell_x=int(np.floor(body_obj.position[0]/grid_cell_size));cell_y=int(np.floor(body_obj.position[1]/grid_cell_size));grid_cells.setdefault((cell_x,cell_y),[]).append(body_idx)
    collision_pairs=set()
    for(cell_x,cell_y),body_indices_in_cell in grid_cells.items():
        for offset_x,offset_y in neighbor_offsets:
            neighbor_indices=grid_cells.get((cell_x+offset_x,cell_y+offset_y),[])
            for body_idx_i in body_indices_in_cell:
                body_i=body_list[body_idx_i]
                for body_idx_j in neighbor_indices:
                    if body_idx_j<=body_idx_i:continue
                    body_j=body_list[body_idx_j];distance_vector=body_i.position-body_j.position
                    if np.dot(distance_vector,distance_vector)<(body_i.radius+body_j.radius)**2:collision_pairs.add((body_idx_i,body_idx_j))
    return list(collision_pairs)
def find_union_find_root(parent_mapping,element):
    while parent_mapping[element]!=element:parent_mapping[element]=parent_mapping[parent_mapping[element]];element=parent_mapping[element]
    return element
def union_find_union(parent_mapping,rank_mapping,elem_a,elem_b):
    root_a,root_b=find_union_find_root(parent_mapping,elem_a),find_union_find_root(parent_mapping,elem_b)
    if root_a==root_b:return
    if rank_mapping[root_a]<rank_mapping[root_b]:root_a,root_b=root_b,root_a
    parent_mapping[root_b]=root_a;rank_mapping[root_a]+=(rank_mapping[root_a]==rank_mapping[root_b])
def merge_collided_bodies(body_list,merged_body_indices):
    mass_values=np.array([body_list[idx].mass for idx in merged_body_indices]);total_mass_merged=float(mass_values.sum());merged_position=sum(body_list[idx].mass*body_list[idx].position for idx in merged_body_indices)/total_mass_merged;merged_velocity=sum(body_list[idx].mass*body_list[idx].velocity for idx in merged_body_indices)/total_mass_merged;merged_color=tuple(int(sum(body_list[idx].color[color_channel]*body_list[idx].mass for idx in merged_body_indices)/total_mass_merged)for color_channel in range(3))
    from Config import mass_to_radius;merged_radius=mass_to_radius(total_mass_merged);representative_index=min(merged_body_indices)
    return representative_index,Body(total_mass_merged,merged_position,merged_velocity,merged_color,index=representative_index,radius=merged_radius)
def process_collisions_with_merge_delay(body_list,collision_list,collision_tracker,current_step,merge_delay_frames,tracked_body_index):
    collision_pair_set={tuple(sorted(pair))for pair in collision_list}
    for pair_key in collision_pair_set:
        if pair_key not in collision_tracker:collision_tracker[pair_key]=current_step
    for pair_key in list(collision_tracker.keys()):
        if pair_key not in collision_pair_set:collision_tracker.pop(pair_key,None)
    eligible_pairs=[pair for pair in collision_pair_set if current_step-collision_tracker[pair]>=merge_delay_frames]
    if not eligible_pairs:return tracked_body_index
    affected_bodies=set([idx for pair_a,pair_b in eligible_pairs for idx in(pair_a,pair_b)]);parent_map={idx:idx for idx in affected_bodies};rank_map={idx:0 for idx in affected_bodies}
    for pair_a,pair_b in eligible_pairs:union_find_union(parent_map,rank_map,pair_a,pair_b)
    merged_groups={}
    for body_idx in affected_bodies:root_idx=find_union_find_root(parent_map,body_idx);merged_groups.setdefault(root_idx,set()).add(body_idx)
    group_representative={root:min(indices)for root,indices in merged_groups.items()};body_group_mapping={}
    for root,indices in merged_groups.items():
        for body_idx in indices:body_group_mapping[body_idx]=root
    old_to_new_index_map={};new_body_list=[];created_groups=set()
    for body_idx,body_obj in enumerate(body_list):
        if body_idx in body_group_mapping:
            root_idx=body_group_mapping[body_idx];representative_idx=group_representative[root_idx]
            if representative_idx not in created_groups:rep_idx,merged_body=merge_collided_bodies(body_list,merged_groups[root_idx]);new_body_list.append(merged_body);new_body_id=len(new_body_list)-1;[old_to_new_index_map.update({merged_body_idx:new_body_id}) for merged_body_idx in merged_groups[root_idx]];created_groups.add(representative_idx)
        else:new_body_list.append(body_obj);old_to_new_index_map[body_idx]=len(new_body_list)-1
    for new_body_idx,body_obj in enumerate(new_body_list):body_obj.index=new_body_idx
    body_list[:]=new_body_list
    if tracked_body_index is not None and tracked_body_index in old_to_new_index_map:tracked_body_index=old_to_new_index_map[tracked_body_index]
    new_collision_tracker={}
    for(pair_a,pair_b),collision_time in collision_tracker.items():
        if pair_a in old_to_new_index_map and pair_b in old_to_new_index_map:
            new_idx_a,new_idx_b=old_to_new_index_map[pair_a],old_to_new_index_map[pair_b]
            if new_idx_a!=new_idx_b:
                pair_key=(new_idx_a,new_idx_b)if new_idx_a<new_idx_b else(new_idx_b,new_idx_a);new_collision_tracker[pair_key]=min(new_collision_tracker.get(pair_key,collision_time),collision_time)
    collision_tracker.clear();collision_tracker.update(new_collision_tracker);return tracked_body_index