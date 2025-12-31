import os
import re
import h5py
import numpy as np
import sys
sys.path.append('/data/Project/videopolicy')
from lib.utils.transformation import *

# Define base directories
base_dir = '/data/Project/videopolicy/rgbd_data/'
input_dir = os.path.join(base_dir, 'data_std')
out_dir = os.path.join(base_dir, 'data_dp3')

# Function to check if filename is digit.hdf5
def is_valid_hdf5(filename):
    return re.match(r'^\d+\.hdf5$', filename) is not None

def get_pointcloud(depth, mask, K):
    h, w = depth.shape
    assert depth.shape == mask.shape == (h, w)
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    valid = mask.astype(bool)
    z = depth[valid] /1000
    if len(z) == 0:
        return np.empty((0, 3), dtype=np.float32)
    x = (u[valid] - K[0, 2]) * z / K[0, 0]
    y = (v[valid] - K[1, 2]) * z / K[1, 1]
    xyz = np.stack((x, y, z), axis=-1)
    return xyz

def downsample_pc(xyz, target_points=4096):
    n = len(xyz)
    if n > target_points:
        indices = np.random.choice(n, target_points, replace=False)
        return xyz[indices]
    elif n < target_points:
        pad = np.zeros((target_points - n, 3), dtype=np.float32)
        return np.concatenate([xyz, pad], axis=0)
    else:
        return xyz

# Walk through input_dir to find all valid hdf5 files
for root, dirs, files in os.walk(input_dir):
    for file in files:
        if is_valid_hdf5(file):
            # Original file path
            file_path = os.path.join(root, file)
            # Relative path from input_dir
            rel_path = os.path.relpath(root, input_dir)
            # Output path
            output_path = os.path.join(out_dir, rel_path, file)
            # if os.path.exists(output_path):
            #     print(f'Already exists: {output_path}')
            #     continue
            
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            
            with h5py.File(file_path, 'r') as orig_f:

                
                # Read required data
                rgb = orig_f['top_camera_rgb'][:]
                depth = orig_f['top_camera_depth'][:]
                mask = orig_f['mask'][:]
                hand_rot = orig_f['hand_rot'][:]
                hand_trans = orig_f['hand_trans'][:]
                hand_pose = orig_f['hand_pose'][:]
                hand_betas = orig_f['hand_betas'][:]
                print(hand_rot.shape)
                print(hand_trans.shape)
                print(hand_pose.shape)
                print(hand_betas.shape)
                # (2, 135, 3)
                # (2, 135, 3)
                # (2, 135, 45)
                # (2, 135, 10)

                hand_rot = np.transpose(hand_rot, axes=(1, 0, 2))
                hand_trans = np.transpose(hand_trans, axes=(1, 0, 2))
                hand_pose = np.transpose(hand_pose, axes=(1, 0, 2))
                hand_betas = np.transpose(hand_betas, axes=(1, 0, 2))
                print(hand_rot.shape)
                print(hand_trans.shape)
                print(hand_pose.shape)
                print(hand_betas.shape)
                # (135, 2, 3)
                # (135, 2, 3)
                # (135, 2, 45)
                # (135, 2, 10)



                # Compute norms for each joint's axis-angle (rotation magnitude in radians)
                # Thumb bend: MCP + IP
                thumb_bend = np.linalg.norm(hand_pose[:, :, 3:6], axis=2) + np.linalg.norm(hand_pose[:, :, 6:9], axis=2)
                # Index bend: MCP + PIP + DIP
                index_bend = np.linalg.norm(hand_pose[:, :, 9:12], axis=2) + np.linalg.norm(hand_pose[:, :, 12:15], axis=2) + np.linalg.norm(hand_pose[:, :, 15:18], axis=2)
                # Middle bend: MCP + PIP + DIP
                middle_bend = np.linalg.norm(hand_pose[:, :, 18:21], axis=2) + np.linalg.norm(hand_pose[:, :, 21:24], axis=2) + np.linalg.norm(hand_pose[:, :, 24:27], axis=2)
                # Ring bend: MCP + PIP + DIP
                ring_bend = np.linalg.norm(hand_pose[:, :, 27:30], axis=2) + np.linalg.norm(hand_pose[:, :, 30:33], axis=2) + np.linalg.norm(hand_pose[:, :, 33:36], axis=2)
                # Pinky bend: MCP + PIP + DIP
                pinky_bend = np.linalg.norm(hand_pose[:, :, 36:39], axis=2) + np.linalg.norm(hand_pose[:, :, 39:42], axis=2) + np.linalg.norm(hand_pose[:, :, 42:45], axis=2)
                # Thumb rotation w.r.t. index: CMC
                thumb_rot = np.linalg.norm(hand_pose[:, :, 0:3], axis=2)
                # Stack into (2, 135, 6) array: [thumb_bend, index_bend, middle_bend, ring_bend, pinky_bend, thumb_rot]
                angles = np.stack([thumb_bend, index_bend, middle_bend, ring_bend, pinky_bend, thumb_rot], axis=2)
                # Normalize each dimension to [0, 1] based on max observed per dimension
                max_per_dim = np.max(angles, axis=(0, 1))  # Shape (6,)
                max_per_dim[max_per_dim == 0] = 1  # Avoid division by zero if no variation (rare)
                normalized_angles = angles / max_per_dim[None, None, :]  # Broadcast division
                # print(normalized_angles.shape) 
                print('normalized_angles.shape----', normalized_angles.shape)  # Normalized 6D vectors
                # (46, 2, 6)
                

                meta = orig_f['meta']
                resolution = meta['resolution'][:]
                cam_K = meta['cam_K'][:]
                
                T, h, w = rgb.shape[:3]
                
                # Create state
                # hand_features = np.concatenate((hand_rot, hand_trans, normalized_angles), axis=-1)
                # state = np.concatenate((hand_features[:,0,:]), axis=1)     
                hand_trans_left = hand_trans[:,0,:]
                hand_rot_left = hand_rot[:,0,:] 
                normalized_angles_left = normalized_angles[:,0,:]

                hand_quaternion_left = angle_axis_to_quaternion(hand_rot_left)


                state = np.concatenate((hand_trans_left, hand_quaternion_left, normalized_angles_left), axis=-1)        
                print(state.shape)
                print('state[0]--------', state[0])
                

                # [-0.07638868  0.04799238  0.49341723  0.20729361  0.87338614 -0.42296672 0.12379473 ]

                # Create action
                action = np.zeros_like(state)
                if T > 1:
                    action[:-1] = state[1:]
                action[-1] = state[-1]
                
                # Compute point clouds
                pc_list = []
                for t in range(T):
                    xyz_t = get_pointcloud(depth[t], mask[t], cam_K)
                    xyz_down = downsample_pc(xyz_t)
                    pc_list.append(xyz_down)
                
                pc_array = np.stack(pc_list, axis=0) if pc_list else np.empty((0, 4096, 3), dtype=np.float32)
                print(pc_array.shape)
                
                # Create new HDF5 file and copy original contents
                with h5py.File(output_path, 'w') as out_f:
                    # Copy all keys from original
                    for key in orig_f.keys():
                        orig_f.copy(key, out_f)
                    
                    # Save state and action
                    out_f.create_dataset('state', data=state)
                    out_f.create_dataset('action', data=action)
                    
                    # Save point cloud array
                    out_f.create_dataset('top_camera_pc', data=pc_array)
            
            print(f'Processed and saved: {output_path}')