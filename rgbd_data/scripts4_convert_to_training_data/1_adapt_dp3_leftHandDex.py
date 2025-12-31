import os
import re
import h5py
import numpy as np
import sys
sys.path.append('/data/Project/videopolicy')
from lib.utils.transformation import *
from lib.utils.transformation_hand import *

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


                meta = orig_f['meta']
                resolution = meta['resolution'][:]
                cam_K = meta['cam_K'][:]
                
                T, h, w = rgb.shape[:3]
                
                # Create state
                # hand_features = np.concatenate((hand_rot, hand_trans, normalized_angles), axis=-1)
                # state = np.concatenate((hand_features[:,0,:]), axis=1)     
                hand_trans_left = hand_trans[:,0,:]
                hand_rot_left = hand_rot[:,0,:] 
                hand_pose_left = hand_pose[:,0,:]

                hand_quaternion_left = angle_axis_to_quaternion(hand_rot_left)
                # optional: mano2dex
                hand_pose_left = mano2dex(hand_pose_left)
                # print(hand_pose_left)
                # print(hand_pose_left.shape)  # (50, 6)
                
                state = np.concatenate((hand_trans_left, hand_quaternion_left, hand_pose_left), axis=-1)        
                # print(state.shape)
                # print('state[0]--------', state[0])
                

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