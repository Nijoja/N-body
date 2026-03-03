import numpy as np
import Config,Physics
from Render import Camera3D
from vispy import app

def auto_center_camera_3d(camera,body_list):
    if len(body_list)>0 and camera.view is not None:positions=np.array([b.position for b in body_list],dtype=np.float64);center=(positions.max(0)+positions.min(0))/2.0;span=np.max(positions.max(0)-positions.min(0));scaled_center=center/1e15;camera.view.camera.center=scaled_center;camera.view.camera.distance=max(span/1e15*2.0,100.0)
def main_simulation_loop():
    while True:
        simulation_mode=None
        camera=Camera3D(Config.WIDTH,Config.HEIGHT,Config.DEPTH,headless=False,menu_mode=True)
        camera.render()
        while simulation_mode is None:app.process_events();simulation_mode=camera.get_menu_selection();import time;time.sleep(0.016)
        camera.set_menu_mode(False)
        if simulation_mode==1:Config.radius_mode='solar';body_list=Config.generate_solar_system();softening_parameter=Config.SOFTENING_SOLAR;merge_delay_steps=45;draw_trail_enabled=True;draw_vectors_enabled=True;render_skip_interval=2
        else:Config.radius_mode='generic';body_list=Config.generate_mass_cloud(500,(1e23,1e30),100,(Config.WIDTH,Config.HEIGHT));softening_parameter=Config.SOFTENING_GENERIC;merge_delay_steps=0;draw_trail_enabled=False;draw_vectors_enabled=False;render_skip_interval=2
        leapfrog=Physics.Leapfrog(Config.G,Config.theta,capacity=4,softening_parameter=softening_parameter,use_barnes_hut=True);leapfrog.reset(body_list)
        print(f"\n{'='*60}\nSIMULATION MODE: {'SOLAR SYSTEM'if simulation_mode==1 else 'N-BODY'}\nBodies: {len(body_list)}\nPhysics Engine: Barnes-Hut Octree (O(n log n))\nGravitational Constant (G): {Config.G:.2e}\nTimestep (dt): {Config.dt:.2e}\nOpening Angle (theta): {Config.theta}\nSoftening Parameter: {softening_parameter:.2e}\n{'='*60}\n")
        auto_center_camera_3d(camera,body_list);camera.render()
        tracked_body_index=None;collision_pair_tracker={};simulation_step=0;simulation_running=True;dt_base=Config.dt;substeps_per_frame=1
        while simulation_running:
            try:
                simulation_running,tracked_body_index,draw_tree_enabled,draw_vectors_enabled,draw_trail_enabled,substeps_per_frame=camera.process_input_events(tracked_body_index)
                if not simulation_running:break
                for _ in range(substeps_per_frame):leapfrog_accel,kdtree,octree=leapfrog.step(float(dt_base));leapfrog.sync_bodies(body_list)
                if simulation_step<5 or simulation_step%500==0:
                    if len(leapfrog_accel)>0:max_accel=np.max(np.linalg.norm(leapfrog_accel,axis=1));max_velocity=np.max(np.linalg.norm(leapfrog.vel,axis=1));print(f"\n[Step {simulation_step}] GRAVITY CHECK (dt={dt_base:.2e}, speed=x{substeps_per_frame}):\n  Total bodies: {len(body_list)}\n  Max acceleration: {max_accel:.6e}\n  Max velocity: {max_velocity:.6e}")if simulation_step<5 else print(f"[Step {simulation_step}] Max accel: {max_accel:.6e} | Max velocity: {max_velocity:.6e} (speed=x{substeps_per_frame})")
                display_accel=Physics.compute_acceleration_pairwise_exclude_body(leapfrog.pos,leapfrog.mass,Config.G,exclude_body_index=0,softening_distance_squared=leapfrog.softening_sq)if simulation_mode==1 else leapfrog_accel
                collision_pairs=Physics.detect_collisions_using_kdtree(body_list,max(16,8*max(b.radius for b in body_list)if body_list else 50));tracked_body_index=Physics.process_collisions_merge_delay(body_list,collision_pairs,collision_pair_tracker,simulation_step,merge_delay_steps,tracked_body_index)
                if len(leapfrog.pos)!=len(body_list):leapfrog.reset(body_list)
                if simulation_step%render_skip_interval==0:camera.update_particles(body_list,display_accel,simulation_step,octree,is_solar_system=(simulation_mode==1))
                simulation_step+=1;app.process_events()
            except KeyboardInterrupt:break
        if camera.canvas is not None:camera.canvas.close()
        camera.set_menu_mode(True);camera.set_return_to_menu(False)
if __name__=='__main__':main_simulation_loop()
