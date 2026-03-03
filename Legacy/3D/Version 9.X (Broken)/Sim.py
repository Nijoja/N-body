import pygame
import numpy as np
import Config,Physics
from Render import Camera3D
pygame.init()
font_system=pygame.font.SysFont("Arial",18);display_window=pygame.display.set_mode((Config.WIDTH,Config.HEIGHT));clock_timer=pygame.time.Clock()
def display_menu_and_get_mode(display_screen,font_object):
    option1_button=pygame.Rect(0,0,420,70);option2_button=pygame.Rect(0,0,420,70);option1_button.center=(Config.WIDTH//2,Config.HEIGHT//2-60);option2_button.center=(Config.WIDTH//2,Config.HEIGHT//2+40)
    while True:
        for event in pygame.event.get():
            if event.type==pygame.QUIT:pygame.quit();raise SystemExit
        pressed_keys=pygame.key.get_pressed()
        if pressed_keys[pygame.K_1]:return 1
        if pressed_keys[pygame.K_2]:return 2
        display_screen.fill((20,20,20));text_solar=font_object.render("1) Solar System",True,(240,240,240));text_nbody=font_object.render("2) N-Body",True,(240,240,240));pygame.draw.rect(display_screen,(60,60,60),option1_button,border_radius=8);pygame.draw.rect(display_screen,(60,60,60),option2_button,border_radius=8);display_screen.blit(text_solar,text_solar.get_rect(center=option1_button.center));display_screen.blit(text_nbody,text_nbody.get_rect(center=option2_button.center));pygame.display.flip();clock_timer.tick(60)
def process_user_input_events(camera,tracked_body_index,body_list,draw_tree_flag,draw_vectors_flag,draw_trail_flag,substeps_value):
    return_to_menu_flag=False;new_substeps=substeps_value
    for event in pygame.event.get():
        if event.type==pygame.QUIT:return False,tracked_body_index,draw_tree_flag,draw_vectors_flag,draw_trail_flag,return_to_menu_flag,new_substeps
        elif event.type==pygame.KEYDOWN:
            if event.key==pygame.K_q:draw_tree_flag=not draw_tree_flag
            elif event.key==pygame.K_v:draw_vectors_flag=not draw_vectors_flag
            elif event.key==pygame.K_t:draw_trail_flag=not draw_trail_flag
            elif event.key==pygame.K_m:return_to_menu_flag=True
            elif event.key in(pygame.K_EQUALS,pygame.K_PLUS,pygame.K_KP_PLUS):new_substeps=min(new_substeps*2,128);print(f"[+] simulation speed x{new_substeps}")
            elif event.key in(pygame.K_MINUS,pygame.K_KP_MINUS):new_substeps=max(new_substeps//2,1);print(f"[-] simulation speed x{new_substeps}")
            elif event.key==pygame.K_COMMA and(event.mod&pygame.KMOD_SHIFT):Config.theta=Config.theta/2.0;print(f"[<] theta decreased to{Config.theta:.2f}")
            elif event.key==pygame.K_PERIOD and(event.mod&pygame.KMOD_SHIFT):Config.theta=Config.theta*2.0;print(f"[>] theta increased to{Config.theta:.2f}")
    return True,tracked_body_index,draw_tree_flag,draw_vectors_flag,draw_trail_flag,return_to_menu_flag,new_substeps
def auto_center_camera_3d(camera,body_list):
    if len(body_list)>0 and camera.view is not None:positions=np.array([b.position for b in body_list],dtype=np.float64);center=(positions.max(0)+positions.min(0))/2.0;span=np.max(positions.max(0)-positions.min(0));scaled_center=center/1e15;camera.view.camera.center=scaled_center;camera.view.camera.distance=max(span/1e15*2.0,100.0)
def main_simulation_loop():
    font_system=pygame.font.SysFont("Arial",18);display_window=pygame.display.set_mode((Config.WIDTH,Config.HEIGHT));pygame.display.set_caption("N-Body Simulation");clock_timer=pygame.time.Clock()
    while True:
        simulation_mode=display_menu_and_get_mode(display_window,font_system);camera=Camera3D(Config.WIDTH,Config.HEIGHT,Config.DEPTH,headless=False)
        if simulation_mode==1:Config.radius_mode='solar';body_list=Config.generate_solar_system();softening_parameter=Config.SOFTENING_SOLAR;merge_delay_steps=45;draw_trail_enabled=True;draw_vectors_enabled=True;render_skip_interval=2
        else:Config.radius_mode='generic';body_list=Config.generate_mass_cloud(500,(1e23,1e30),100,(Config.WIDTH,Config.HEIGHT));softening_parameter=Config.SOFTENING_GENERIC;merge_delay_steps=0;draw_trail_enabled=False;draw_vectors_enabled=False;render_skip_interval=2
        leapfrog=Physics.Leapfrog(Config.G,Config.theta,capacity=4,softening_parameter=softening_parameter,use_barnes_hut=True);leapfrog.reset(body_list)
        print(f"\n{'='*60}\nSIMULATION MODE: {'SOLAR SYSTEM'if simulation_mode==1 else 'N-BODY'}\nBodies: {len(body_list)}\nPhysics Engine: Barnes-Hut Octree (O(n log n))\nGravitational Constant (G): {Config.G:.2e}\nTimestep (dt): {Config.dt:.2e}\nOpening Angle (theta): {Config.theta}\nSoftening Parameter: {softening_parameter:.2e}\n{'='*60}\n")
        auto_center_camera_3d(camera,body_list);camera.render()
        tracked_body_index=None;collision_pair_tracker={};simulation_step=0;simulation_running=True;dt_base=Config.dt;substeps_per_frame=1
        while simulation_running:
            try:
                running_continue,tracked_body_index,draw_tree_enabled,draw_vectors_enabled,draw_trail_enabled,return_to_menu,substeps_per_frame=process_user_input_events(camera,tracked_body_index,body_list,False,False,False,substeps_per_frame)
                if not running_continue or return_to_menu:break
                for _ in range(substeps_per_frame):leapfrog_accel,kdtree,octree=leapfrog.step(float(dt_base));leapfrog.sync_bodies(body_list)
                if simulation_step<5 or simulation_step%500==0:
                    if len(leapfrog_accel)>0:max_accel=np.max(np.linalg.norm(leapfrog_accel,axis=1));max_velocity=np.max(np.linalg.norm(leapfrog.vel,axis=1));print(f"\n[Step {simulation_step}] GRAVITY CHECK (dt={dt_base:.2e}, speed=x{substeps_per_frame}):\n  Total bodies: {len(body_list)}\n  Max acceleration: {max_accel:.6e}\n  Max velocity: {max_velocity:.6e}")if simulation_step<5 else print(f"[Step {simulation_step}] Max accel: {max_accel:.6e} | Max velocity: {max_velocity:.6e} (speed=x{substeps_per_frame})")
                display_accel=Physics.compute_acceleration_pairwise_exclude_body(leapfrog.pos,leapfrog.mass,Config.G,exclude_body_index=0,softening_distance_squared=leapfrog.softening_sq)if simulation_mode==1 else leapfrog_accel
                collision_pairs=Physics.detect_collisions_using_kdtree(body_list,max(16,8*max(b.radius for b in body_list)if body_list else 50));tracked_body_index=Physics.process_collisions_merge_delay(body_list,collision_pairs,collision_pair_tracker,simulation_step,merge_delay_steps,tracked_body_index)
                if len(leapfrog.pos)!=len(body_list):leapfrog.reset(body_list)
                if simulation_step%render_skip_interval==0:camera.update_particles(body_list,display_accel,simulation_step,octree,is_solar_system=(simulation_mode==1))
                simulation_step+=1;clock_timer.tick(255)
            except KeyboardInterrupt:break
        if camera.canvas is not None:camera.canvas.close()
        try:
            pygame.display.set_mode((Config.WIDTH,Config.HEIGHT));again_prompt=display_window.copy();again_prompt.fill((20,20,20));text=font_system.render("Run again? (y/n)",True,(240,240,240));again_prompt.blit(text,(Config.WIDTH//2-100,Config.HEIGHT//2));pygame.display.flip()
            while True:
                for event in pygame.event.get():
                    if event.type==pygame.QUIT:pygame.quit();raise SystemExit
                    if event.type==pygame.KEYDOWN:
                        if event.key==pygame.K_y:break
                        if event.key==pygame.K_n:pygame.quit();raise SystemExit
                pygame.time.Clock().tick(30)
        except:break
if __name__=='__main__':main_simulation_loop()
