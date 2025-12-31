import h5py
import open3d as o3d
import numpy as np
import os
import time

import sys

import torch
sys.path.insert(0, os.path.dirname(__file__))
from hawor.utils.process import get_mano_faces, run_mano, run_mano_left

def visualize_point_clouds_single_window(hdf5_path, output_folder):
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
    
    with h5py.File(hdf5_path, 'r') as f:
        pred_trans = f['pred_trans'][:]
        pred_rot = f['pred_rot'][:]
        pred_hand_pose = f['pred_hand_pose'][:]
        pred_betas = f['pred_betas'][:]
        R_c2w_sla_all = f['R_c2w_sla_all'][:]
        t_c2w_sla_all = f['t_c2w_sla_all'][:]


    pred_trans = torch.from_numpy(pred_trans)
    pred_rot = torch.from_numpy(pred_rot)
    pred_hand_pose = torch.from_numpy(pred_hand_pose)
    pred_betas = torch.from_numpy(pred_betas)



    num_frames = pred_trans.shape[1] -1

    #--------
 
    # vis sequence for this video
    hand2idx = {
        "left": 0,
        "right": 1,
    }
    vis_start = 0
    vis_end = pred_trans.shape[1] - 1
            
    # get faces
    faces = get_mano_faces()
    faces_new = np.array([[92, 38, 234],
            [234, 38, 239],
            [38, 122, 239],
            [239, 122, 279],
            [122, 118, 279],
            [279, 118, 215],
            [118, 117, 215],
            [215, 117, 214],
            [117, 119, 214],
            [214, 119, 121],
            [119, 120, 121],
            [121, 120, 78],
            [120, 108, 78],
            [78, 108, 79]])
    faces_right = np.concatenate([faces, faces_new], axis=0)

    # get right hand vertices
    hand = 'right'
    hand_idx = hand2idx[hand]
    # get low level mesh (absolute wrt world) from low dim states (hand shape, pose, rot, trans) by running mano model
    pred_glob_r = run_mano(pred_trans[hand_idx:hand_idx+1, vis_start:vis_end], pred_rot[hand_idx:hand_idx+1, vis_start:vis_end], pred_hand_pose[hand_idx:hand_idx+1, vis_start:vis_end], betas=pred_betas[hand_idx:hand_idx+1, vis_start:vis_end])
    print(pred_glob_r.keys())  # dict_keys(['joints', 'vertices'])
    print(pred_glob_r['joints'].shape)
    print(pred_glob_r['vertices'].shape)
    # torch.Size([1, 120, 21, 3])
    # torch.Size([1, 120, 778, 3])
    right_verts = pred_glob_r['vertices'][0]
    right_dict = {
            'vertices': right_verts.unsqueeze(0),
            'faces': faces_right,
        }

    # get left hand vertices
    faces_left = faces_right[:,[0,2,1]]
    hand = 'left'
    hand_idx = hand2idx[hand]
    pred_glob_l = run_mano_left(pred_trans[hand_idx:hand_idx+1, vis_start:vis_end], pred_rot[hand_idx:hand_idx+1, vis_start:vis_end], pred_hand_pose[hand_idx:hand_idx+1, vis_start:vis_end], betas=pred_betas[hand_idx:hand_idx+1, vis_start:vis_end])
    left_verts = pred_glob_l['vertices'][0]
    left_dict = {
            'vertices': left_verts.unsqueeze(0),
            'faces': faces_left,
        }

    #--------


    right_verts= right_verts.detach().cpu().numpy()
    left_verts = left_verts.detach().cpu().numpy()



    vis = o3d.visualization.VisualizerWithKeyCallback()
    vis.create_window(width=1280, height=720, window_name="Hand Visualization - N/P: Navigate, Q: Quit, S: Save, R: Reset")
    
    coord_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1)
    left_pcd = o3d.geometry.PointCloud()
    right_pcd = o3d.geometry.PointCloud()
    camera_sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.02)
    camera_line = o3d.geometry.LineSet()
    camera_coord = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.05)
    
    vis.add_geometry(coord_frame)
    vis.add_geometry(left_pcd)
    vis.add_geometry(right_pcd)
    vis.add_geometry(camera_sphere)
    vis.add_geometry(camera_line)
    vis.add_geometry(camera_coord)
    
    opt = vis.get_render_option()
    opt.background_color = np.asarray([1, 1, 1])
    opt.point_size = 3.0
    
    current_frame = 0
    is_running = True
    
    def fit_view_to_scene(vis, left_points, right_points, camera_pos):
        view_ctl = vis.get_view_control()
        all_points = np.vstack([left_points, right_points, camera_pos.reshape(1, -1)])
        temp_pcd = o3d.geometry.PointCloud()
        temp_pcd.points = o3d.utility.Vector3dVector(all_points)
        bbox = temp_pcd.get_axis_aligned_bounding_box()
        center = bbox.get_center()
        view_ctl.set_lookat(center)
        view_ctl.set_front([0, 0, -1])
        view_ctl.set_up([0, -1, 0])
        vis.reset_view_point(True)
    
    def update_frame(frame_idx):
        nonlocal camera_sphere, camera_coord
        left_points = left_verts[frame_idx]
        right_points = right_verts[frame_idx]
        camera_pos = t_c2w_sla_all[frame_idx]
        camera_rot = R_c2w_sla_all[frame_idx]
        
        left_pcd.points = o3d.utility.Vector3dVector(left_points)
        left_pcd.paint_uniform_color([1, 0, 0])
        right_pcd.points = o3d.utility.Vector3dVector(right_points)
        right_pcd.paint_uniform_color([0, 0, 1])
        
        new_camera_sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.02)
        new_camera_sphere.translate(camera_pos)
        new_camera_sphere.paint_uniform_color([0, 1, 0])
        vis.remove_geometry(camera_sphere, reset_bounding_box=False)
        camera_sphere = new_camera_sphere
        vis.add_geometry(camera_sphere, reset_bounding_box=False)
        
        camera_forward = camera_rot @ np.array([0, 0, 0.1])
        camera_line_points = np.array([camera_pos, camera_pos + camera_forward])
        camera_line.points = o3d.utility.Vector3dVector(camera_line_points)
        camera_line.lines = o3d.utility.Vector2iVector([[0, 1]])
        camera_line.colors = o3d.utility.Vector3dVector([[0, 1, 0]])
        
        new_camera_coord = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.05)
        new_camera_coord.rotate(camera_rot, center=(0, 0, 0))
        new_camera_coord.translate(camera_pos)
        vis.remove_geometry(camera_coord, reset_bounding_box=False)
        camera_coord = new_camera_coord
        vis.add_geometry(camera_coord, reset_bounding_box=False)
        
        vis.update_geometry(left_pcd)
        vis.update_geometry(right_pcd)
        vis.update_geometry(camera_sphere)
        vis.update_geometry(camera_line)
        vis.update_geometry(camera_coord)
        
        if frame_idx == 0:
            fit_view_to_scene(vis, left_points, right_points, camera_pos)
    
    def next_callback(vis):
        nonlocal current_frame
        current_frame = (current_frame + 1) % num_frames
        update_frame(current_frame)
        return False
    
    def prev_callback(vis):
        nonlocal current_frame
        current_frame = (current_frame - 1) % num_frames
        update_frame(current_frame)
        return False
    
    def quit_callback(vis):
        nonlocal is_running
        is_running = False
        return False
    
    def save_callback(vis):
        screenshot_path = os.path.join(output_folder, f"frame_{current_frame:04d}.png")
        vis.capture_screen_image(screenshot_path)
        return False
    
    def reset_view_callback(vis):
        left_points = left_verts[current_frame]
        right_points = right_verts[current_frame]
        camera_pos = t_c2w_sla_all[current_frame]
        fit_view_to_scene(vis, left_points, right_points, camera_pos)
        return False
    
    vis.register_key_callback(ord("N"), next_callback)
    vis.register_key_callback(ord("P"), prev_callback)
    vis.register_key_callback(ord("Q"), quit_callback)
    vis.register_key_callback(ord("S"), save_callback)
    vis.register_key_callback(ord("R"), reset_view_callback)
    
    update_frame(current_frame)
    
    while is_running:
        vis.poll_events()
        vis.update_renderer()
        time.sleep(0.01)
    
    vis.destroy_window()

if __name__ == "__main__":
    seq_folder = '/data/Project/test_projects/HaWoR/example/video_0/'
    hdf5_path = os.path.join(seq_folder, "hawor_mano_output.hdf5")
    output_folder = os.path.join(seq_folder, "point_cloud_visualizations")
    visualize_point_clouds_single_window(hdf5_path, output_folder)