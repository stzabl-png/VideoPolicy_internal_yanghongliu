# Python standard library imports
import os
import time
import yaml

# Third-party library imports
import numpy as np
import torch
from omegaconf import OmegaConf

# Local imports
from diffusion_policy_3d.common.pytorch_util import dict_apply
from inference_utils.utils import (load_config, update_array)
from train import TrainDP3Workspace

from datetime import datetime

import sys
import open3d as o3d
import h5py
import cv2


sys.path.insert(0, os.path.dirname(__file__))





# Add the parent directory of haworb to path
haworb_parent = 'rgbd_data/thirdparty/HaWoR'
sys.path.insert(0, haworb_parent)
from hawor.utils.process import get_mano_faces, run_mano, run_mano_left




# Register now resolver
def now_resolver(pattern: str):
    """Handle ${now:} time formatting"""
    return datetime.now().strftime(pattern)

# Register resolvers
OmegaConf.register_new_resolver("now", now_resolver, replace=True)
OmegaConf.register_new_resolver("eval", eval, replace=True)

class SimplifiedInference:
    def __init__(self):
        self.config = self.load_inference_config()
        self.device = torch.device('cuda:0')
        self.init_controller()
        self.init_utils_and_data()

    def load_inference_config(self):
        config_path = os.path.join(os.path.dirname(__file__), 'inference_utils', 'config.yaml')
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)

    def init_controller(self):
        main_config_path = os.path.join(os.path.dirname(__file__), 'diffusion_policy_3d', 'config', 'dp3.yaml')
        task_config_path = os.path.join(os.path.dirname(__file__), 'diffusion_policy_3d', 'config', 'task', 'grasping.yaml')
        
        self.cfg = load_config(
            main_config_path=main_config_path,
            task_config_path=task_config_path
        )

        workspace = TrainDP3Workspace(self.cfg)

        start_ckpt_path = '/data/Project/videopolicy/dp3/outputs/grasping-dp3-251125_seed0/checkpoints/latest.ckpt'

        workspace.load_checkpoint(path=start_ckpt_path)
        print(f"Loaded checkpoint from {start_ckpt_path}")

        self.policy = workspace.model
        self.policy.eval().to(self.device)

    def init_utils_and_data(self):
        self.state_dim = self.cfg.task.shape_meta.obs.state.shape[0]
        self.state_buffer = np.zeros((self.cfg.n_obs_steps, self.state_dim))
        
        self.n_pc = self.cfg.task.shape_meta.obs.point_cloud.shape[0]
        self.third_pc_buffer = np.zeros((self.cfg.n_obs_steps, self.n_pc, 3))

        # Initialize data buffers and video writer
        # self.top_camera_buffer_save          = []
        # self.top_camera_depth_buffer_save    = []
        # self.mask_buffer_save                = []
        self.top_camera_pc_buffer_save       = []
        self.state_buffer_save               = []
        self.action_buffer_save              = []

        self.current_episode_dir = '/data/Project/videopolicy/dp3/inference/10/'
        width, height = 640, 480
        fps = 20
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        video_path = os.path.join(self.current_episode_dir, 'video.mp4')
        self.video_writer = cv2.VideoWriter(
            video_path,
            fourcc, fps, (width * 3, height))
        


    def load_hdf5_data(self, file_path):
        import h5py
        with h5py.File(file_path, 'r') as f:
            pc = np.array(f['top_camera_pc'][0])
            state = np.array(f['state'][0])
        return pc, state

    def get_obs(self, state, third_pc):
        self.third_pc_buffer = update_array(self.third_pc_buffer.copy(), third_pc)
        self.state_buffer = update_array(self.state_buffer.copy(), state)
        obs = {
            "point_cloud": self.third_pc_buffer.copy(),
            "state": self.state_buffer.copy()
        }
        return obs.copy()

    def process_obs(self, env_obs, shape_meta):
        obs_dict_np = {}
        obs_shape_meta = shape_meta['obs']
        
        for key, attr in obs_shape_meta.items():
            type = attr.get('type', 'low_dim')
            if type == 'point_cloud':
                obs_dict_np[key] = env_obs[key].astype(np.float32)
            elif type == 'low_dim':
                obs_dict_np[key] = env_obs[key].astype(np.float32)
        
        return obs_dict_np

    def run_inference(self):
        pc_path = '/data/Project/videopolicy/rgbd_data/data_dp3/test/10.hdf5'
        pc, state = self.load_hdf5_data(pc_path)
        
        obs = self.get_obs(state, pc)
        obs_dict_np = self.process_obs(env_obs=obs, shape_meta=self.cfg.task.shape_meta)
        obs_dict = dict_apply(obs_dict_np, lambda x: torch.from_numpy(x).unsqueeze(0).to(self.device))

        with torch.no_grad():
            action_pred = self.policy.predict_action(obs_dict)
            action = action_pred['action_pred'].detach().to('cpu').numpy()[0]

        print("First raw action chunk:")
        print(action)

        # Extract parameters from action
        action_t = torch.from_numpy(action)
        T_pred = action.shape[0]

        left_start = 0
        right_start = 61
        dim_rot = 3
        dim_trans = 3
        dim_pose = 45
        dim_betas = 10

        left_rot = action_t[:, left_start:left_start+dim_rot]
        left_trans = action_t[:, left_start+dim_rot:left_start+dim_rot+dim_trans]
        left_pose = action_t[:, left_start+dim_rot+dim_trans:left_start+dim_rot+dim_trans+dim_pose]
        left_betas = action_t[:, left_start+dim_rot+dim_trans+dim_pose:left_start+dim_rot+dim_trans+dim_pose+dim_betas]

        right_rot = action_t[:, right_start:right_start+dim_rot]
        right_trans = action_t[:, right_start+dim_rot:right_start+dim_rot+dim_trans]
        right_pose = action_t[:, right_start+dim_rot+dim_trans:right_start+dim_rot+dim_trans+dim_pose]
        right_betas = action_t[:, right_start+dim_rot+dim_trans+dim_pose:right_start+dim_rot+dim_trans+dim_pose+dim_betas]

        # Add batch dim
        left_rot = left_rot.unsqueeze(0)
        left_trans = left_trans.unsqueeze(0)
        left_pose = left_pose.unsqueeze(0)
        left_betas = left_betas.unsqueeze(0)

        right_rot = right_rot.unsqueeze(0)
        right_trans = right_trans.unsqueeze(0)
        right_pose = right_pose.unsqueeze(0)
        right_betas = right_betas.unsqueeze(0)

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
        faces_left = faces_right[:, [0, 2, 1]]

        # Run mano for right
        pred_glob_r = run_mano(right_trans, right_rot, right_pose, betas=right_betas)
        right_verts = pred_glob_r['vertices'][0].detach().cpu().numpy()

        # Run mano for left
        pred_glob_l = run_mano_left(left_trans, left_rot, left_pose, betas=left_betas)
        left_verts = pred_glob_l['vertices'][0].detach().cpu().numpy()

        # Object point cloud
        object_pc = pc

        # Visualization
        output_folder = 'dp3/point_cloud_visualizations'
        if not os.path.exists(output_folder):
            os.makedirs(output_folder)

        vis = o3d.visualization.VisualizerWithKeyCallback()
        vis.create_window(width=1280, height=720, window_name="Hand and Object Visualization - N/P: Navigate, Q: Quit, S: Save, R: Reset")

        coord_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1)
        left_pcd = o3d.geometry.PointCloud()
        right_pcd = o3d.geometry.PointCloud()
        object_pcd = o3d.geometry.PointCloud()

        vis.add_geometry(coord_frame)
        vis.add_geometry(left_pcd)
        vis.add_geometry(right_pcd)
        vis.add_geometry(object_pcd)

        opt = vis.get_render_option()
        opt.background_color = np.asarray([1, 1, 1])
        opt.point_size = 3.0

        # Set object pcd once
        object_pcd.points = o3d.utility.Vector3dVector(object_pc)
        object_pcd.paint_uniform_color([0, 1, 0])  # Green
        vis.update_geometry(object_pcd)

        current_frame = 0
        is_running = True
        num_frames = T_pred

        def fit_view_to_scene(vis, left_points, right_points, object_points):
            view_ctl = vis.get_view_control()
            all_points = np.vstack([left_points, right_points, object_points])
            temp_pcd = o3d.geometry.PointCloud()
            temp_pcd.points = o3d.utility.Vector3dVector(all_points)
            bbox = temp_pcd.get_axis_aligned_bounding_box()
            center = bbox.get_center()
            view_ctl.set_lookat(center)
            view_ctl.set_front([0, 0, -1])
            view_ctl.set_up([0, -1, 0])
            vis.reset_view_point(True)

        def update_frame(frame_idx):
            left_points = left_verts[frame_idx]
            right_points = right_verts[frame_idx]

            left_pcd.points = o3d.utility.Vector3dVector(left_points)
            left_pcd.paint_uniform_color([1, 0, 0])
            right_pcd.points = o3d.utility.Vector3dVector(right_points)
            right_pcd.paint_uniform_color([0, 0, 1])

            vis.update_geometry(left_pcd)
            vis.update_geometry(right_pcd)

            if frame_idx == 0:
                fit_view_to_scene(vis, left_points, right_points, object_pc)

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
            fit_view_to_scene(vis, left_points, right_points, object_pc)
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


        self.record_frame(
            state=state.copy(),
            action=action.copy(),
            # top_camera=self.top_camera.copy(),
            # top_camera_depth=self.top_camera_depth[...,None].copy(),
            # mask=mask.copy(),
            top_camera_pc=object_pc.copy()
        )


        self.close_episode()

    def record_frame(self, state, action, top_camera_pc):
        """Record single frame data to buffer"""
        # Add to buffer
        self.state_buffer_save.append(state)
        self.action_buffer_save.append(action)
        # self.top_camera_buffer_save.append(top_camera)
        # self.top_camera_depth_buffer_save.append(top_camera_depth)
        # self.mask_buffer_save.append(mask)
        self.top_camera_pc_buffer_save.append(top_camera_pc)



    def close_episode(self):
        """Save data for the entire episode"""
        # if self.args.save_deployment_data:
        # Convert lists to numpy arrays

        state_array = np.array(self.state_buffer_save)
        action_array = np.array(self.action_buffer_save)
        # top_camera_array = np.array(self.top_camera_buffer_save)
        # top_camera_depth_array = np.array(self.top_camera_depth_buffer_save)
        # mask_array = np.array(self.mask_buffer_save)
        top_camera_pc_array = np.array(self.top_camera_pc_buffer_save)


        # Save h5 file in the current episode directory
        h5_path = os.path.join(self.current_episode_dir, "data.hdf5")
        
        with h5py.File(h5_path, 'w') as f:
            f.create_dataset('state', data=state_array)
            f.create_dataset('action', data=action_array)
            # f.create_dataset('top_camera', data=top_camera_array)
            # f.create_dataset('top_camera_depth', data=top_camera_depth_array)
            # f.create_dataset('mask', data=mask_array)
            f.create_dataset('top_camera_pc', data=top_camera_pc_array)


        # self.log(f"Total number of frames in this episode: {len(self.right_cam_buffer)}.")
        
        # Close video writer and create new one
        self.video_writer.release()
        
        # self.log("Episode ends.")

        # self.log_file.close()
















if __name__ == "__main__":
    system = SimplifiedInference()
    system.run_inference()