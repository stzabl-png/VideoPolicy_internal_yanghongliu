import h5py
import numpy as np
import open3d as o3d
import os
import time
import sys
import torch

scale_hawor2truth = 1.0  
sys.path.insert(0, os.path.dirname(__file__))
from hawor.utils.process import get_mano_faces, run_mano, run_mano_left
import argparse

hand_camera_coord_size = 0.4*0.5
scene_camera_coord_size = 0.6*0.5
world_coord_size = 0.5*0.5

def visualize_scene_and_hands(scene_path, hands_path):

   
    # Load scene data
    with h5py.File(scene_path, 'r') as f_scene:
        scene_pc_data = f_scene['top_camera_pc'][:] # Array of shape (num_frames,) with dtype=object, each is (N, 6)
    num_frames_scene = len(scene_pc_data)
   
    # Load hands data
    with h5py.File(hands_path, 'r') as f_hands:
        pred_trans = f_hands['pred_trans'][:]
        pred_rot = f_hands['pred_rot'][:]
        pred_hand_pose = f_hands['pred_hand_pose'][:]
        pred_betas = f_hands['pred_betas'][:]
        R_c2w_sla_all = f_hands['R_c2w_sla_all'][:]
        t_c2w_sla_all = f_hands['t_c2w_sla_all'][:]
    print(pred_trans.shape)
    print(pred_rot.shape)
    print(R_c2w_sla_all.shape)
    print(t_c2w_sla_all.shape)
    # (2, 80, 3)
    # (2, 80, 3)
    # (80, 3, 3)
    # (80, 3)

    print(pred_trans[0,0,:])
    print(pred_rot[0,0,:])
    # [-0.12844442  0.14221323  0.4749715 ]
    # [ 2.144055  -1.7048026  0.6753873]
    
    # R_c2w_sla_all *= scale_hawor2truth  # Do not scale rotation matrix
    t_c2w_sla_all *= scale_hawor2truth

    pred_trans[0,:,:] = pred_trans[0,0,:]
    pred_rot[0,:,:] = pred_rot[0,0,:]
    pred_hand_pose = np.zeros(pred_hand_pose.shape)

    pred_hand_pose[0, [1,3,5,7,9,11,13,15,17,19,21,23,25,27,29], 44] = -np.pi/2
    print(pred_hand_pose.shape)
    print(pred_hand_pose[0, :, :])
    '''
    Joints 0-2 (axis-angle indices 0:9): Index finger




    0 (0:3): Metacarpophalangeal (MCP)
    1 (3:6): Proximal interphalangeal (PIP)
    2 (6:9): Distal interphalangeal (DIP)

    Joints 3-5 (axis-angle indices 9:18): Middle finger
    3 (9:12): MCP
    4 (12:15): PIP
    5 (15:18): DIP

    Joints 6-8 (axis-angle indices 18:27): Pinky finger !
    6 (18:21): MCP
    7 (21:24): PIP
    8 (24:27): DIP

    Joints 9-11 (axis-angle indices 27:36): Ring finger !
    9 (27:30): MCP
    10 (30:33): PIP
    11 (33:36): DIP



    36 thumb CMC. -np.pi/2: rotate around index from flat to back
    37 thumb CMC. -np.pi/2: rotate from index finger towards wrist  
    38 thumb CMC. -np.pi/2: rotate from flat towards palm 

    39 thumb MCP. -np.pi/2: rotate around itself
    40 thumb MCP. -np.pi/2: rotate from index finger towards wrist  
    41 thumb MCP. -np.pi/2: rotate from flat towards palm
    
    42 thumb IP. -np.pi/2: rotate around index from flat to back
    43 thumb IP. -np.pi/2: rotate from index finger towards wrist  
    44 thumb IP. -np.pi/2: rotate from flat towards palm 

    '''





    pred_trans = torch.from_numpy(pred_trans)
    pred_rot = torch.from_numpy(pred_rot)
    pred_hand_pose = torch.from_numpy(pred_hand_pose)
    pred_betas = torch.from_numpy(pred_betas)
    num_frames_hands = pred_trans.shape[1] - 1
    num_frames = min(num_frames_scene, num_frames_hands)
    # Hand processing
    hand2idx = {
        "left": 0,
        "right": 1,
    }
    vis_start = 0
    vis_end = pred_trans.shape[1] - 1
           
    # Get faces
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
    # Get right hand vertices
    hand = 'right'
    hand_idx = hand2idx[hand]
    pred_glob_r = run_mano(pred_trans[hand_idx:hand_idx+1, vis_start:vis_end], pred_rot[hand_idx:hand_idx+1, vis_start:vis_end], pred_hand_pose[hand_idx:hand_idx+1, vis_start:vis_end], betas=pred_betas[hand_idx:hand_idx+1, vis_start:vis_end])
    right_verts = pred_glob_r['vertices'][0]
    # Get left hand vertices
    faces_left = faces_right[:, [0, 2, 1]]
    hand = 'left'
    hand_idx = hand2idx[hand]
    pred_glob_l = run_mano_left(pred_trans[hand_idx:hand_idx+1, vis_start:vis_end], pred_rot[hand_idx:hand_idx+1, vis_start:vis_end], pred_hand_pose[hand_idx:hand_idx+1, vis_start:vis_end], betas=pred_betas[hand_idx:hand_idx+1, vis_start:vis_end])
    left_verts = pred_glob_l['vertices'][0]
    right_verts = right_verts.detach().cpu().numpy()
    left_verts = left_verts.detach().cpu().numpy()
    right_verts = right_verts * scale_hawor2truth
    left_verts = left_verts * scale_hawor2truth
    # Visualization setup
    vis = o3d.visualization.VisualizerWithKeyCallback()
    vis.create_window(width=1280, height=720, window_name="Scene and Hand Visualization - N/P: Navigate, Q: Quit, S: Save, R: Reset")
   
   
    scene_pcd = o3d.geometry.PointCloud()
    left_pcd = o3d.geometry.PointCloud()
    right_pcd = o3d.geometry.PointCloud()

    world_coord = o3d.geometry.TriangleMesh.create_coordinate_frame(size=world_coord_size)
    scene_camera_coord = o3d.geometry.TriangleMesh.create_coordinate_frame(size=scene_camera_coord_size)
    hand_camera_coord = o3d.geometry.TriangleMesh.create_coordinate_frame(size=hand_camera_coord_size)

    vis.add_geometry(world_coord)
    vis.add_geometry(scene_pcd)
    vis.add_geometry(left_pcd)
    vis.add_geometry(right_pcd)
    # vis.add_geometry(scene_camera_sphere)
    # vis.add_geometry(scene_camera_line)
    vis.add_geometry(scene_camera_coord)
    # vis.add_geometry(hand_camera_sphere)
    # vis.add_geometry(hand_camera_line)
    vis.add_geometry(hand_camera_coord)
   
    opt = vis.get_render_option()
    opt.background_color = np.asarray([1, 1, 1])
    opt.point_size = 3.0
   
    current_frame = 0
    is_running = True
   
    def fit_view_to_scene(vis, scene_points, left_points, right_points, cam_pos):
        all_points = np.vstack([left_points, right_points, cam_pos.reshape(1, -1)])
        if len(scene_points) > 0:
            all_points = np.vstack([all_points, scene_points])
        temp_pcd = o3d.geometry.PointCloud()
        temp_pcd.points = o3d.utility.Vector3dVector(all_points)
        bbox = temp_pcd.get_axis_aligned_bounding_box()
        center = bbox.get_center()
        view_ctl = vis.get_view_control()
        view_ctl.set_lookat(center)
        view_ctl.set_front([0, 0, -1])
        view_ctl.set_up([0, -1, 0])
        vis.reset_view_point(True)
   
    def update_frame(frame_idx):
        # nonlocal scene_camera_sphere, scene_camera_coord, hand_camera_sphere, hand_camera_coord
        nonlocal scene_camera_coord, hand_camera_coord
        left_points = left_verts[frame_idx]
        right_points = right_verts[frame_idx]
        hand_cam_pos = t_c2w_sla_all[frame_idx]
        hand_cam_rot = R_c2w_sla_all[frame_idx]
       
        # Update hands
        left_pcd.points = o3d.utility.Vector3dVector(left_points)
        left_pcd.paint_uniform_color([1, 0, 0])
        right_pcd.points = o3d.utility.Vector3dVector(right_points)
        right_pcd.paint_uniform_color([0, 0, 1])
       
        # Update scene - transform to world frame
        scene_frame_pc = scene_pc_data[frame_idx]
        scene_points = np.array([])
        if len(scene_frame_pc) > 0:
            cam_points = scene_frame_pc[:, :3]
            world_points = (hand_cam_rot @ cam_points.T).T + hand_cam_pos
            # world_points = cam_points
            colors = scene_frame_pc[:, 3:] / 255.0
            scene_pcd.points = o3d.utility.Vector3dVector(world_points)
            scene_pcd.colors = o3d.utility.Vector3dVector(colors)
            scene_points = world_points
        else:
            scene_pcd.clear()
       

       
        new_scene_camera_coord = o3d.geometry.TriangleMesh.create_coordinate_frame(size=scene_camera_coord_size)
        new_scene_camera_coord.rotate(hand_cam_rot, center=(0, 0, 0))
        new_scene_camera_coord.translate(hand_cam_pos)
        vis.remove_geometry(scene_camera_coord, reset_bounding_box=False)
        scene_camera_coord = new_scene_camera_coord
        vis.add_geometry(scene_camera_coord, reset_bounding_box=False)
       
       
        new_hand_camera_coord = o3d.geometry.TriangleMesh.create_coordinate_frame(size=hand_camera_coord_size)
        new_hand_camera_coord.rotate(hand_cam_rot, center=(0, 0, 0))
        new_hand_camera_coord.translate(hand_cam_pos)
        vis.remove_geometry(hand_camera_coord, reset_bounding_box=False)
        hand_camera_coord = new_hand_camera_coord
        vis.add_geometry(hand_camera_coord, reset_bounding_box=False)
       
        vis.update_geometry(world_coord)
        vis.update_geometry(scene_pcd)
        vis.update_geometry(left_pcd)
        vis.update_geometry(right_pcd)
        # vis.update_geometry(scene_camera_sphere)
        # vis.update_geometry(scene_camera_line)
        vis.update_geometry(scene_camera_coord)
        # vis.update_geometry(hand_camera_sphere)
        # vis.update_geometry(hand_camera_line)
        vis.update_geometry(hand_camera_coord)
       
        if frame_idx == 0:
            is_fit_view_to_scene = input('is_fit_view_to_scene?')
            if is_fit_view_to_scene:
                fit_view_to_scene(vis, scene_points, left_points, right_points, hand_cam_pos)
   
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
   
    # def save_callback(vis):
    #     screenshot_path = os.path.join(output_folder, f"frame_{current_frame:04d}.png")
    #     vis.capture_screen_image(screenshot_path)
    #     return False
   
    def reset_view_callback(vis):
        scene_frame_pc = scene_pc_data[current_frame]
        scene_points = np.array([])
        if len(scene_frame_pc) > 0:
            cam_points = scene_frame_pc[:, :3]
            hand_cam_rot = R_c2w_sla_all[current_frame]
            hand_cam_pos = t_c2w_sla_all[current_frame]
            scene_points = (hand_cam_rot @ cam_points.T).T + hand_cam_pos
        left_points = left_verts[current_frame]
        right_points = right_verts[current_frame]
        hand_cam_pos = t_c2w_sla_all[current_frame]
        fit_view_to_scene(vis, scene_points, left_points, right_points, hand_cam_pos)
        return False
   
    vis.register_key_callback(ord("N"), next_callback)
    vis.register_key_callback(ord("P"), prev_callback)
    vis.register_key_callback(ord("Q"), quit_callback)
    # vis.register_key_callback(ord("S"), save_callback)
    vis.register_key_callback(ord("R"), reset_view_callback)
   
    update_frame(current_frame)
   
    while is_running:
        vis.poll_events()
        vis.update_renderer()
        # time.sleep(0.001)
   
    vis.destroy_window()




if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--hands_path")
    parser.add_argument("--scene_path")
    args = parser.parse_args()

    hands_path = args.hands_path   #'video_data/outputs/hawor/4/hawor_mano_output.hdf5'
    scene_path = args.scene_path   #"video_data/outputs/megasam_pc/4.hdf5"
    visualize_scene_and_hands(scene_path, hands_path)

'''
conda activate hawor
python rgbd_data/thirdparty/HaWoR/z_scale_hawor_and_scene_test_finger.py --hands_path /data/Project/videopolicy/rgbd_data/outputs/hawor/middle/0/hawor_mano_output.hdf5 --scene_path  /data/Project/videopolicy/rgbd_data/data_dp3_hawor_vis/middle/0.hdf5


'''


