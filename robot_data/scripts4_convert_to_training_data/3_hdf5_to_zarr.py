import os
import h5py
import numpy as np
# import zarr
import sys 

# Add the project root to Python path
current_script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(current_script_dir))
print(project_root)
sys.path.insert(0, project_root)

from lib.utils.replay_buffer import ReplayBuffer
# from pathlib import Path
from tqdm import tqdm
import re

# Define base directories
base_dir = '/data/Project/videopolicy/robot_data/'
hdf5_dir = os.path.join(base_dir, 'data_dp3')
zarr_dir = os.path.join(base_dir, 'data_zarr')

# Function to check if filename is digit.hdf5
def is_valid_hdf5(filename):
    return re.match(r'^\d+\.hdf5$', filename) is not None

def process_single_hdf5(h5_path, episode_idx):
    with h5py.File(h5_path, 'r') as f:
        # Read main data
        state = f['state'][:]
        action = f['action'][:]
        # Read point clouds
        top_cam_pc = f['top_camera_pc'][:]


    # Create episode dict
    episode = {
        'state': state,
        'action': action,
        'point_cloud': top_cam_pc,
    }

    for key, value in episode.items():
        if isinstance(value, np.ndarray):
            print(f"{key}: {value.shape}")
        else:
            print(f"{key}: Not a numpy array")


    return episode_idx, episode

if __name__ == "__main__":
    os.environ['HDF5_USE_FILE_LOCKING'] = 'FALSE'

    data_name_list = os.listdir(hdf5_dir)
    data_name_list.sort()
    print(data_name_list)

    for data_name in data_name_list:
        input_folder = os.path.join(hdf5_dir, data_name)
        output_zarr_path = os.path.join(zarr_dir, data_name)

        # Create output directory and replay buffer
        os.makedirs(os.path.dirname(output_zarr_path), exist_ok=True)
        replay_buffer = ReplayBuffer.create_from_path(output_zarr_path, mode='w')

        # Collect all HDF5 files recursively
        h5_files = []
        for root, dirs, files in os.walk(input_folder):
            for file in files:
                if file.endswith('.hdf5'):
                    full_path = os.path.join(root, file)
                    h5_files.append(full_path)
        h5_files.sort()

        # Print found files
        print(f"Found {len(h5_files)} HDF5 files in {input_folder}:")
        for idx, file_path in enumerate(h5_files, 1):
            print(f"{idx}. {file_path}")

        current_episode_idx = 0
        for h5_path in tqdm(h5_files):
            print(f"\nProcessing: {h5_path}")
            result = process_single_hdf5(h5_path, current_episode_idx)
            if result is not None:
                _, episode = result
                replay_buffer.add_episode(episode, compressors='disk')
                current_episode_idx += 1