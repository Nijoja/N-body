import pygame,numpy as np
import Config,Physics
from Render import Camera
pygame.init();font_system=pygame.font.SysFont("Arial",18);display_window=pygame.display.set_mode((Config.WIDTH,Config.HEIGHT));clock_timer=pygame.time.Clock()
def display_menu_and_get_mode(display_screen,font_object):
    option1_button=pygame.Rect(0,0,420,70);option2_button=pygame.Rect(0,0,420,70);option1_button.center=(Config.WIDTH//2,Config.HEIGHT//2-60);option2_button.center=(Config.WIDTH//2,Config.HEIGHT//2+40)
    while True:
        for event in pygame.event.get():
            if event.type==pygame.QUIT:pygame.quit();raise SystemExit
        pressed_keys=pygame.key.get_pressed()
        if pressed_keys[pygame.K_1]:return 1
        if pressed_keys[pygame.K_2]:return 2
        display_screen.fill((20,20,20));text_solar=font_object.render("1) Solar System",True,(240,240,240));text_nbody=font_object.render("2) N-Body",True,(240,240,240));pygame.draw.rect(display_screen,(60,60,60),option1_button,border_radius=8);pygame.draw.rect(display_screen,(60,60,60),option2_button,border_radius=8);display_screen.blit(text_solar,text_solar.get_rect(center=option1_button.center));display_screen.blit(text_nbody,text_nbody.get_rect(center=option2_button.center));pygame.display.flip();clock_timer.tick(60)
def auto_center_camera_to_all_bodies(camera_object,body_list,margin_fraction=0.1):
    body_positions=np.array([body.position for body in body_list]);minimum_position=body_positions.min(0);maximum_position=body_positions.max(0);center_point=(minimum_position+maximum_position)/2;spatial_range=np.maximum(maximum_position-minimum_position,1);width,height=Config.WIDTH,Config.HEIGHT;zoom_x=(1-margin_fraction)*width/spatial_range[0];zoom_y=(1-margin_fraction)*height/spatial_range[1];camera_object.zoom_level=max(0.05,min(zoom_x,zoom_y,5.0));camera_object.camera_offset=center_point-np.array([width,height])/camera_object.zoom_level/2
def process_user_input_events(camera_object,tracked_body_index,body_list,draw_tree_flag,draw_vectors_flag,draw_trail_flag):
    camera_object.apply_keyboard_pan()
    return_to_menu_flag=False
    for event in pygame.event.get():
        if event.type==pygame.QUIT:return False,tracked_body_index,draw_tree_flag,draw_vectors_flag,draw_trail_flag,return_to_menu_flag
        elif event.type==pygame.MOUSEWHEEL:camera_object.apply_mouse_wheel_zoom(event.y,Config.WIDTH,Config.HEIGHT)
        elif event.type==pygame.MOUSEBUTTONDOWN and event.button==1:
            mouse_position=np.array(pygame.mouse.get_pos());world_position=camera_object.screen_to_world_coordinates(mouse_position)
            for body in body_list:
                if np.linalg.norm(world_position-body.position)<body.radius:tracked_body_index=body.index;break
            else:tracked_body_index=None
        elif event.type==pygame.KEYDOWN:
            if event.key==pygame.K_0:Config.dt_dynamic=not Config.dt_dynamic
            elif event.key==pygame.K_q:draw_tree_flag=not draw_tree_flag
            elif event.key==pygame.K_v:draw_vectors_flag=not draw_vectors_flag
            elif event.key==pygame.K_t:draw_trail_flag=not draw_trail_flag
            elif event.key==pygame.K_m:return_to_menu_flag=True
            elif event.key in(pygame.K_EQUALS,pygame.K_PLUS,pygame.K_KP_PLUS):Config.dt=min(Config.dt*2.0,1.0)
            elif event.key in(pygame.K_MINUS,pygame.K_KP_MINUS):Config.dt=max(Config.dt/2.0,1e-8)
            elif event.key==pygame.K_COMMA and(event.mod&pygame.KMOD_SHIFT):Config.theta=max(Config.theta/2.0,0.1)
            elif event.key==pygame.K_PERIOD and(event.mod&pygame.KMOD_SHIFT):Config.theta=min(Config.theta*2.0,20.0)
    return True,tracked_body_index,draw_tree_flag,draw_vectors_flag,draw_trail_flag,return_to_menu_flag
def select_quadtree_capacity_based_on_body_count(body_count):
    if body_count<500:return Config.QUADTREE_CAP_SMALL
    elif body_count<3000:return Config.QUADTREE_CAP_MEDIUM
    elif body_count<15000:return Config.QUADTREE_CAP_LARGE
    else:return Config.QUADTREE_CAP_HUGE
def main_simulation_loop():
    while True:
        simulation_mode=display_menu_and_get_mode(display_window,font_system);particle_trail=[];simulation_step=0;tracked_body_index=None;collision_pair_tracker={}
        camera_viewport=Camera()
        if simulation_mode==1:
            Config.radius_mode='solar';body_list=Config.generate_solar_system();tree_capacity=Config.QUADTREE_CAP_SMALL;softening_parameter=Config.SOFTENING_SOLAR;leapfrog_integrator=Physics.Leapfrog(Config.G,Config.theta,capacity=tree_capacity,softening_parameter=softening_parameter);leapfrog_integrator.reset(body_list);auto_center_camera_to_all_bodies(camera_viewport,body_list);merge_delay_steps=45;draw_trail_enabled=True;draw_vectors_enabled=True;render_skip_interval=1;draw_tree_enabled=False
        else:
            Config.radius_mode='generic';body_list=Config.generate_mass_cloud(5000,(1e23,1e30),1000,(Config.WIDTH,Config.HEIGHT));tree_capacity=select_quadtree_capacity_based_on_body_count(len(body_list));softening_parameter=Config.SOFTENING_GENERIC;auto_center_camera_to_all_bodies(camera_viewport,body_list);leapfrog_integrator=Physics.Leapfrog(Config.G,Config.theta,capacity=tree_capacity,softening_parameter=softening_parameter);leapfrog_integrator.reset(body_list);merge_delay_steps=0;draw_trail_enabled=False;draw_vectors_enabled=False;render_skip_interval=1;draw_tree_enabled=False
        simulation_running=True
        while simulation_running:
            simulation_running,tracked_body_index,draw_tree_enabled,draw_vectors_enabled,draw_trail_enabled,return_to_menu=process_user_input_events(camera_viewport,tracked_body_index,body_list,draw_tree_enabled,draw_vectors_enabled,draw_trail_enabled)
            if return_to_menu:break
            camera_viewport.track_body_with_camera(body_list,tracked_body_index,Config.WIDTH,Config.HEIGHT)
            if Config.dt_dynamic and len(body_list)>0:
                particle_count=len(body_list)
                calc_dt=Config.dt*np.log10(particle_count*2)/np.log10(100000/particle_count)
                calc_dt=max(1e-7,min(1.0,calc_dt))
            else:
                calc_dt=Config.dt
            physics_acceleration,particle_tree=leapfrog_integrator.step(float(calc_dt))
            leapfrog_integrator.sync_bodies(body_list)
            if simulation_mode==1:display_acceleration=Physics.compute_acceleration_pairwise_exclude_body(leapfrog_integrator.position_array,leapfrog_integrator.mass_array,Config.G,exclude_body_index=0,softening_distance_squared=leapfrog_integrator.softening_distance_squared)
            else:display_acceleration=physics_acceleration
            collision_pairs=Physics.detect_collisions_using_spatial_grid(body_list,max(16,8*max(body.radius for body in body_list)))
            tracked_body_index=Physics.process_collisions_with_merge_delay(body_list,collision_pairs,collision_pair_tracker,simulation_step,merge_delay_steps,tracked_body_index)
            if leapfrog_integrator.position_array is None or len(leapfrog_integrator.position_array)!=len(body_list):leapfrog_integrator.reset(body_list)
            if simulation_step%render_skip_interval==0:camera_viewport.render_complete_scene(display_window,body_list,display_acceleration,particle_trail,simulation_step,font_system,clock_timer,tracked_body_index,particle_tree,draw_trail_enabled,draw_vectors_enabled,draw_tree_enabled,hud_update_frequency=4,current_dt=calc_dt)
            clock_timer.tick(255);simulation_step+=1
        if not simulation_running:break
if __name__=='__main__':
    main_simulation_loop()