import pygame;import numpy as np
from Config import WIDTH,HEIGHT


class Camera:
    __slots__=('camera_offset','zoom_level','zoom_speed','pan_speed','last_hud_update_milliseconds','hud_text_cache')
    def __init__(self):self.camera_offset=np.array([0.0,0.0]);self.zoom_level=1.0;self.zoom_speed=0.1;self.pan_speed=20;self.last_hud_update_milliseconds=0;self.hud_text_cache={}
    def world_to_screen_coordinates(self,world_position):return(world_position-self.camera_offset)*self.zoom_level
    def screen_to_world_coordinates(self,screen_position):return screen_position/self.zoom_level+self.camera_offset
    def get_visible_bounds(self,screen_width,screen_height):return(*self.camera_offset,*(np.array([screen_width,screen_height])/self.zoom_level))
    def track_body_with_camera(self,body_list,tracked_body_index,screen_width,screen_height):
        if tracked_body_index is None:return
        tracked_body=next((body for body in body_list if body.index==tracked_body_index),None)
        if tracked_body:self.camera_offset=tracked_body.position-(np.array([screen_width/2,screen_height/2])/self.zoom_level)
    def apply_keyboard_pan(self):
        pressed_keys=pygame.key.get_pressed();pan_adjustment=self.zoom_level**-1*self.pan_speed;self.camera_offset+=np.array([pan_adjustment*(pressed_keys[pygame.K_RIGHT]-pressed_keys[pygame.K_LEFT]),pan_adjustment*(pressed_keys[pygame.K_DOWN]-pressed_keys[pygame.K_UP])])
    def apply_mouse_wheel_zoom(self,wheel_direction,screen_width=WIDTH,screen_height=HEIGHT):
        screen_center=np.array([screen_width/2,screen_height/2])
        world_center_before=screen_center/self.zoom_level+self.camera_offset
        self.zoom_level*=1+self.zoom_speed*wheel_direction
        self.zoom_level=max(0.01,min(self.zoom_level,100))
        self.camera_offset=world_center_before-screen_center/self.zoom_level
    def render_complete_scene(self,display_surface,body_list,acceleration_array,particle_trail_list,current_step,font_object,clock_object,tracked_body_index,quadtree_structure,draw_trails_enabled,draw_vectors_enabled,draw_tree_enabled=False,hud_update_frequency=4,current_dt=None):
        display_surface.fill((25,25,25))
        if draw_tree_enabled and quadtree_structure:
            quadtree_structure.draw(display_surface,self.camera_offset,self.zoom_level)
        screen_width,screen_height=display_surface.get_size();off_screen_distance_threshold=2*max(screen_width,screen_height);positions=np.array([body.position for body in body_list]);screen_positions=((positions-self.camera_offset)*self.zoom_level).astype(int);asset_magnitudes=np.linalg.norm(acceleration_array,axis=1);particle_radii=np.array([max(1,int(body.radius*self.zoom_level)) for body in body_list])
        for particle_index,particle_body in enumerate(body_list):
            screen_position_tuple=tuple(screen_positions[particle_index])
            if screen_position_tuple[0]<-off_screen_distance_threshold or screen_position_tuple[0]>off_screen_distance_threshold or screen_position_tuple[1]<-off_screen_distance_threshold or screen_position_tuple[1]>off_screen_distance_threshold:continue
            if draw_trails_enabled and particle_index>0 and current_step%20==0:
                if len(particle_trail_list)>=10*len(body_list):particle_trail_list.pop(0)
                particle_trail_list.append((particle_body.position.copy(),particle_body.color))
            if draw_vectors_enabled and asset_magnitudes[particle_index]>7500:
                vector_endpoint_world=particle_body.position+acceleration_array[particle_index]/255;vector_endpoint_screen_tuple=tuple(((vector_endpoint_world-self.camera_offset)*self.zoom_level).astype(int));pygame.draw.line(display_surface,(200,200,200),screen_position_tuple,vector_endpoint_screen_tuple,2)
            pygame.draw.circle(display_surface,particle_body.color,screen_position_tuple,particle_radii[particle_index])
            if tracked_body_index==particle_body.index:pygame.draw.circle(display_surface,(255,255,255),screen_position_tuple,particle_radii[particle_index]+5,1)
        if draw_trails_enabled:
            for trail_position,trail_color in particle_trail_list:
                trail_screen_vector=self.world_to_screen_coordinates(trail_position);trail_screen_tuple=(int(trail_screen_vector[0]),int(trail_screen_vector[1]))
                if-off_screen_distance_threshold<=trail_screen_tuple[0]<=off_screen_distance_threshold and-off_screen_distance_threshold<=trail_screen_tuple[1]<=off_screen_distance_threshold:pygame.draw.circle(display_surface,trail_color,trail_screen_tuple,1)
        self.update_and_render_hud(display_surface,font_object,clock_object,len(body_list),hud_update_frequency,current_dt);pygame.display.flip()
    def update_and_render_hud(self,display_surface,font_object,clock_object,body_count,hud_frequency,current_dt=None):
        current_time_milliseconds=pygame.time.get_ticks()
        if current_time_milliseconds-self.last_hud_update_milliseconds>int(1000/hud_frequency):
            import Config;dt_display=current_dt if current_dt is not None else Config.dt;self.hud_text_cache['frames_per_second']=font_object.render(f"FPS: {clock_object.get_fps():.1f}",True,(50,255,100));self.hud_text_cache['body_count']=font_object.render(f"Bodies: {body_count}",True,(100,200,255));self.hud_text_cache['time_step']=font_object.render(f"dt: {dt_display:.2e}",True,(255,200,100));self.hud_text_cache['opening_criterion']=font_object.render(f"theta: {Config.theta:.2f}",True,(255,150,150));self.last_hud_update_milliseconds=current_time_milliseconds
        rendered_y_position=10
        for hud_key in['frames_per_second','body_count','time_step','opening_criterion']:
            if hud_key in self.hud_text_cache:display_surface.blit(self.hud_text_cache[hud_key],(10,rendered_y_position));rendered_y_position+=25
