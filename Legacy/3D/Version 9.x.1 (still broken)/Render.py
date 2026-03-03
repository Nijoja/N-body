import numpy as np
from vispy import app, scene
import time
import Config

class Camera3D:
    def __init__(self,width=2000,height=1400,depth=1400,headless=False,menu_mode=False):
        self.width=width;self.height=height;self.depth=depth;self.headless=headless;self.canvas=None;self.view=None;self.scatter=None;self.step_count=0
        self.draw_trails=False;self.draw_vectors=False;self.draw_tree=False;self.tracked_idx=None;self.body_list_ref=None;self.trails=[];self.trail_visual=None;self.max_trail_points=5000;self.vectors_visual=None;self.tree_visual=None
        self.elevation=30.0;self.azimuth=45.0;self.distance=1500.0;self.last_time=time.time();self.frame_times=[];self.hud_update_counter=0;self.last_accel_mag=0.0
        self.menu_mode=menu_mode;self.menu_selection=None;self.return_to_menu_flag=False;self.substeps=1;self.pan_velocity=0.0
        self.mouse_down=False;self.last_mouse_pos=np.array([0,0]);self.tracked_body_marker=None;self.keys_pressed=set()
        if not headless:
            try:
                self.canvas=scene.SceneCanvas(keys='interactive',bgcolor=(0.05,0.05,0.05),size=(width,height),show=True,title='N-Body Simulation 3D')
                self.view=self.canvas.central_widget.add_view()
                self.view.camera=scene.cameras.TurntableCamera(parent=self.view.scene,distance=self.distance,elevation=self.elevation,azimuth=self.azimuth)
                self.canvas.events.key_press.connect(self.on_key_press);self.canvas.events.key_release.connect(self.on_key_release);self.canvas.events.mouse_move.connect(self.on_mouse_move);self.canvas.events.mouse_press.connect(self.on_mouse_press);self.canvas.events.mouse_wheel.connect(self.on_mouse_wheel)
                self._create_menu_overlay()
            except Exception as e:self.canvas=None;self.view=None
    def _create_menu_overlay(self):
        if self.view is None:return
        print("Press 1: SOLAR SYSTEM  |  Press 2: N-BODY")
    def set_menu_mode(self,enabled):self.menu_mode=enabled;print(f"Menu mode: {'ON' if enabled else 'OFF'}")
    def get_menu_selection(self):return self.menu_selection
    def set_return_to_menu(self,flag):self.return_to_menu_flag=flag
    def on_key_press(self,event):
        key=event.key;self.keys_pressed.add(key)
        if self.menu_mode:
            if key=='1':self.menu_selection=1
            elif key=='2':self.menu_selection=2
        else:
            if key=='q':self.draw_tree=not self.draw_tree;print(f"[Q] Octree visualization: {'ON'if self.draw_tree else'OFF'}")
            elif key=='v':self.draw_vectors=not self.draw_vectors;print(f"[V] Acceleration vectors: {'ON'if self.draw_vectors else'OFF'}")
            elif key=='t':
                self.draw_trails=not self.draw_trails
                if not self.draw_trails and self.trail_visual is not None:self.trail_visual.parent=None
                print(f"[T] Particle trails: {'ON'if self.draw_trails else'OFF'}")
            elif key in('equal','plus','shift+equal'):self.substeps=min(self.substeps*2,128);print(f"[+] simulation speed x{self.substeps}")
            elif key=='minus':self.substeps=max(self.substeps//2,1);print(f"[-] simulation speed x{self.substeps}")
            elif key in('comma','shift+comma'):Config.theta=max(Config.theta/2.0,0.1);print(f"[<] theta decreased to{Config.theta:.2f}")
            elif key in('period','shift+period'):Config.theta=min(Config.theta*2.0,20.0);print(f"[>] theta increased to{Config.theta:.2f}")
            elif key=='m':self.return_to_menu_flag=True;print("[M] Returning to menu...")
            elif key=='r':self.view.camera.elevation=30.0;self.view.camera.azimuth=45.0;self.view.camera.distance=self.distance;print("[R] Camera reset")
    def on_key_release(self,event):key=event.key;self.keys_pressed.discard(key)
    def on_mouse_move(self,event):
        if not self.mouse_down:return
        delta=np.array(event.pos)-self.last_mouse_pos;self.view.camera.azimuth-=delta[0]*0.5;self.view.camera.elevation+=delta[1]*0.5;self.view.camera.elevation=max(-90,min(90,self.view.camera.elevation));self.last_mouse_pos=np.array(event.pos)
    def on_mouse_press(self,event):
        if event.button==2:self.mouse_down=True;self.last_mouse_pos=np.array(event.pos)
        elif event.button==1:self._raycast_select_body(event.pos)
    def _raycast_select_body(self,cursor_pos):
        if self.body_list_ref is None or len(self.body_list_ref)==0 or self.view is None:return
        h,w=self.height,self.width;ndc_x=2.0*cursor_pos[0]/w-1.0;ndc_y=1.0-2.0*cursor_pos[1]/h
        near_vec=np.array([ndc_x,ndc_y,-1.0,1.0]);far_vec=np.array([ndc_x,ndc_y,1.0,1.0])
        proj=self.view.camera.get_projection();view=self.view.camera.get_view();mvp_inv=np.linalg.inv(proj@view)
        near_world=(mvp_inv@near_vec)[:3];far_world=(mvp_inv@far_vec)[:3];ray_origin=self.view.camera.pos
        ray_dir_raw=far_world-near_world;ray_dir=ray_dir_raw/np.linalg.norm(ray_dir_raw+1e-10)
        positions_scaled=np.array([b.position/1e15 for b in self.body_list_ref],dtype=np.float64);radii=np.array([max(b.radius,5.0)/1e15 for b in self.body_list_ref])
        closest_t=np.inf;closest_idx=-1
        for i,(pos,rad) in enumerate(zip(positions_scaled,radii)):
            oc=ray_origin-pos;a=np.dot(ray_dir,ray_dir);b=2.0*np.dot(oc,ray_dir);c=np.dot(oc,oc)-rad*rad;disc=b*b-4*a*c
            if disc>=0:t=(-b-np.sqrt(disc))/(2*a)
            if 0<t<closest_t:closest_t=t;closest_idx=i
        if closest_idx>=0:self.tracked_idx=closest_idx;print(f"[SELECT] Selected body {closest_idx}: {self.body_list_ref[closest_idx].color}")
        else:self.tracked_idx=None;print("[SELECT] No body intersected by ray")
    def on_mouse_wheel(self,event):
        scroll=event.delta[1];zoom_factor=1.1 if scroll>0 else 0.9;self.view.camera.distance*=zoom_factor
    def _update_camera_pan(self):
        pan_speed=50.0;pan_amount=pan_speed*0.016 if self.pan_velocity!=0 else 0
        if 'left' in self.keys_pressed or 'a' in self.keys_pressed:self.view.camera.center+=np.array([-pan_amount,0,0])
        if 'right' in self.keys_pressed or 'd' in self.keys_pressed:self.view.camera.center+=np.array([pan_amount,0,0])
        if 'up' in self.keys_pressed or 'w' in self.keys_pressed:self.view.camera.center+=np.array([0,pan_amount,0])
        if 'down' in self.keys_pressed or 's' in self.keys_pressed:self.view.camera.center+=np.array([0,-pan_amount,0])
    def _update_hud_title(self,body_count,is_solar_system):
        if self.canvas is None:return
        fps=len(self.frame_times)/(sum(self.frame_times)+1e-10) if self.frame_times else 0;title=f"N-Body 3D | FPS: {fps:.1f} | Bodies: {body_count} | dt: {Config.dt:.2e} | theta: {Config.theta:.1f} | Accel: {self.last_accel_mag:.2e}"
        title=(f"[SOLAR SYSTEM] " if is_solar_system else f"[N-BODY] ")+title;status_parts=[];status_parts.append("Tree") if self.draw_tree else None;status_parts.append("Vectors") if self.draw_vectors else None;status_parts.append("Trails") if self.draw_trails else None;title+=f" | Status: {','.join(status_parts)}" if status_parts else ""
        try:self.canvas.title=title
        except:pass
    def update_particles(self,body_list,accel_array,step,octree=None,is_solar_system=True):
        if len(body_list)==0 or self.view is None:return
        self.body_list_ref=body_list;self.step_count=step;current_time=time.time();frame_time=current_time-self.last_time;self.last_time=current_time;self.frame_times.append(frame_time)
        if len(self.frame_times)>30:self.frame_times.pop(0)
        if len(accel_array)>0 and accel_array.ndim==2:magnitudes=np.linalg.norm(accel_array,axis=1);self.last_accel_mag=float(np.max(magnitudes)) if len(magnitudes)>0 else 0.0
        positions_physical=np.array([b.position for b in body_list],dtype=np.float64);positions=positions_physical/1e15;positions=positions.astype(np.float32)
        colors=np.array([np.array([1.0,1.0,1.0],dtype=np.float32) if self.tracked_idx is not None and i==self.tracked_idx else np.array(body.color,dtype=np.uint8)/255.0 for i,body in enumerate(body_list)])
        sizes=np.array([max(3,int(b.radius*2)) for b in body_list],dtype=np.float32)
        if self.scatter is not None:self.scatter.parent=None
        self.scatter=scene.visuals.Markers(pos=positions,face_color=colors,size=sizes,parent=self.view.scene)
        self._update_camera_pan()
        if self.tracked_idx is not None and self.tracked_idx<len(positions):tracked_pos=positions[self.tracked_idx];self.view.camera.center=tracked_pos
        if self.draw_trails:self._update_trails(body_list,step)
        elif self.trail_visual is not None:self.trail_visual.parent=None;self.trail_visual=None
        if self.draw_vectors and accel_array is not None and len(accel_array)>0:self._update_acceleration_vectors(positions,accel_array)
        elif self.vectors_visual is not None:self.vectors_visual.parent=None;self.vectors_visual=None
        if self.draw_tree and octree is not None:self._update_tree_visualization(octree)
        elif self.tree_visual is not None:self.tree_visual.parent=None;self.tree_visual=None
        if self.tracked_idx is not None and self.tracked_idx<len(body_list):
            tracked_pos=positions[self.tracked_idx:self.tracked_idx+1]
            if self.tracked_body_marker is None:self.tracked_body_marker=scene.visuals.Markers(pos=tracked_pos,face_color=(1,1,1,0),edge_color=(1,1,1,1),edge_width=2,size=sizes[self.tracked_idx]+10,parent=self.view.scene)
            else:self.tracked_body_marker.set_data(pos=tracked_pos,size=sizes[self.tracked_idx]+10)
        self.hud_update_counter+=1
        if self.hud_update_counter%4==0:self._update_hud_title(len(body_list),is_solar_system)
        if self.canvas:self.canvas.update()
    def _update_trails(self,body_list,step):
        if step%10==0:
            for i,body in enumerate(body_list):
                if self.draw_trails:
                    if len(self.trails)>=self.max_trail_points:self.trails.pop(0)
                    self.trails.append((body.position.copy(),body.color))
        if self.trail_visual is not None:self.trail_visual.parent=None;self.trail_visual=None
        if len(self.trails)>10:trail_positions=np.array([t[0] for t in self.trails],dtype=np.float32);trail_colors=np.array([np.array(t[1],dtype=np.uint8)/255.0 for t in self.trails]);trail_sizes=np.ones(len(self.trails),dtype=np.float32)*2.0;self.trail_visual=scene.visuals.Markers(pos=trail_positions,face_color=trail_colors,size=trail_sizes,parent=self.view.scene)
    def _update_acceleration_vectors(self,positions,accel_array):
        if self.vectors_visual is not None:self.vectors_visual.parent=None;self.vectors_visual=None
        magnitudes=np.linalg.norm(accel_array,axis=1);threshold=np.percentile(magnitudes[magnitudes>1e-10],50) if np.any(magnitudes>0) else 1.0;line_data=[];colors=[]
        for i,(pos,accel,mag) in enumerate(zip(positions,accel_array,magnitudes)):
            if mag>threshold:direction=accel/(mag+1e-10);log_mag=np.log10(mag+1e-20);vec_len=np.clip(log_mag*50,-10,100);dir_norm=direction/np.linalg.norm(direction+1e-10);endpoint=pos+dir_norm*vec_len/1000;line_data.append(pos);line_data.append(endpoint);mag_normalized=min(1.0,mag/(threshold*10));colors.append([mag_normalized,0.2,1.0-mag_normalized,0.8]);colors.append([mag_normalized,0.2,1.0-mag_normalized,0.8])
        if line_data:line_pos=np.array(line_data,dtype=np.float32);colors_array=np.array(colors,dtype=np.float32);self.vectors_visual=scene.visuals.Line(pos=line_pos,color=colors_array,width=2,parent=self.view.scene)
    def _update_tree_visualization(self,octree):
        if self.tree_visual is not None:self.tree_visual.parent=None;self.tree_visual=None
        if octree is not None:
            from Physics import extract_octree_points;tree_points=extract_octree_points(octree,max_points=1000)
            if len(tree_points)>0:self.tree_visual=scene.visuals.Markers(pos=tree_points,face_color=(0.3,0.3,1.0,0.2),edge_color=(0.5,0.5,1.0,0.4),size=4,parent=self.view.scene)
    def process_input_events(self,tracked_body_index):
        app.process_events();running=not self.return_to_menu_flag
        return running,tracked_body_index,self.draw_tree,self.draw_vectors,self.draw_trails,self.substeps
    def render(self):
        if self.canvas:self.canvas.show()
        return self.canvas
