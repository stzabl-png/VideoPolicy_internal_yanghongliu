import os
import re
import h5py
import numpy as np
import sys
sys.path.append('/data/Project/videopolicy')
from lib.utils.transformation import *
from lib.utils.transformation_hand import *

# Define base directories
base_dir = '/data/Project/videopolicy/robot_data/'
input_dir = os.path.join(base_dir, 'data')
out_dir = os.path.join(base_dir, 'data_ego_frame')


base2cam = np.loadtxt('/data/Project/videopolicy/robot_data/base2cam.txt')
cam2base = get_inverse_transformation(base2cam)
coord_transform_base2cam = cam2base
coord_transform_cam2base = base2cam

# Function to check if filename is digit.hdf5
def is_valid_hdf5(filename):
    return re.match(r'^\d+\.hdf5$', filename) is not None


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


            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            
            with h5py.File(file_path, 'r') as orig_f:

                # Read required data
                state  = orig_f['state'][:]
                action = orig_f['action'][:]

                print(state.shape)
                print(action.shape)
              
                # Transform state
                # state_mano = np.zeros((state.shape[0], 7+45))
                # for i in range(len(state)):
                #     state_mano[i, :7] = transform_realman2hawor(state[i,:7], coord_transform_base2cam)
                #     state_mano[i,7: ] = dex2mano(state[i,7:13])
                for i in range(len(state)):
                    state[i, :7] = transform_realman2hawor(state[i,:7], coord_transform_base2cam)

                # Transform action
                # action_mano = np.zeros((action.shape[0], 7+45))
                # for i in range(len(action)):
                #     action_mano[i, :7] = transform_realman2hawor(action[i,:7], coord_transform_base2cam)
                #     action_mano[i,7: ] = dex2mano(action[i,7:13])
                for i in range(len(action)):
                    action[i, :7] = transform_realman2hawor(action[i,:7], coord_transform_base2cam)

                print(state.shape)   # Should now be (n, 13)
                print(action.shape)  # Should now be (n, 13)
                print('state[0]--------', state[1])
                print('action[0]--------', action[0])
                print(state[1]-action[0])

                # plot_frame(state[0,:7])

                # Create new HDF5 file and copy original contents
                with h5py.File(output_path, 'w') as out_f:

                    for key in orig_f.keys():
                        print('key', key)
                        if key not in ['state', 'action']:
                            orig_f.copy(key, out_f)

                    # Save state and action
                    out_f.create_dataset('state',  data=state)
                    out_f.create_dataset('action', data=action)
            
                    for key in out_f.keys():
                        print('key', key)
            print(f'Processed and saved: {output_path}')


