import os
import re
import h5py
import numpy as np

# Define base directories
base_dir = '/data/Project/videopolicy/robot_data/'
input_dir = os.path.join(base_dir, 'data_ego_frame')
out_dir = os.path.join(base_dir, 'data_dp3')
mask_dir = os.path.join(base_dir, 'labels/mask_processed')


cam_K = np.loadtxt('/data/Project/videopolicy/robot_data/cam_K.txt')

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
            print(file_path)
            # Relative path from input_dir
            rel_path = os.path.relpath(root, input_dir)
            # Base name without extension, e.g., '0'
            base_name = os.path.splitext(file)[0]
            # Output path
            output_path = os.path.join(out_dir, rel_path, file)
            # if os.path.exists(output_path):
            #     print(f'Already exists: {output_path}')
            #     continue

            # Construct mask path
            mask_path = os.path.join(mask_dir, rel_path, f'{base_name}.npy')
            if not os.path.exists(mask_path):
                print(f'Mask file not found: {mask_path}')
                continue
            # Read mask
            mask = np.load(mask_path)

            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            
            with h5py.File(file_path, 'r') as in_f:

                
                # Read required data
                rgb    = in_f['top_camera_rgb'][:]
                depth  = in_f['top_camera_depth'][:]
                state  = in_f['state'][:]
                action = in_f['action'][:]

                print(state.shape)
                print(action.shape)


                # # Pad state and action to (281, 122) by adding zeros to the new columns
                # padding_width = 122 - 8
                # state = np.concatenate((state, np.zeros((state.shape[0], padding_width))), axis=1)
                # action = np.concatenate((action, np.zeros((action.shape[0], padding_width))), axis=1)

                print(state.shape)   
                print(action.shape)  

                T, h, w = rgb.shape[:3]
                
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
                    # Save state and action
                    out_f.create_dataset('state',  data=state)
                    out_f.create_dataset('action', data=action)
                    
                    # Save point cloud array
                    out_f.create_dataset('top_camera_pc', data=pc_array)
            
            print(f'Processed and saved: {output_path}')