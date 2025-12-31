import os
import re
import h5py
import numpy as np

# Define base directories
base_dir = 'rgbd_data/'
data_dir = os.path.join(base_dir, 'data')
# mask_dir = os.path.join(base_dir, 'labels/mask_processed')
hawor_dir = os.path.join(base_dir, 'outputs/hawor')
output_dir = os.path.join(base_dir, 'data_std')

# Function to check if filename is digit.hdf5
def is_valid_hdf5(filename):
    return re.match(r'^\d+\.hdf5$', filename) is not None

# Walk through data_dir to find all valid hdf5 files
for root, dirs, files in os.walk(data_dir):
    for file in files:
        print(file)
        if is_valid_hdf5(file):
            # Original file path
            original_path = os.path.join(root, file)
            # Relative path from data_dir
            rel_path = os.path.relpath(root, data_dir)
            # Base name without extension, e.g., '0'
            base_name = os.path.splitext(file)[0]
            
            # # Construct mask path
            # mask_path = os.path.join(mask_dir, rel_path, f'{base_name}.npy')
            # if not os.path.exists(mask_path):
            #     print(f'Mask file not found: {mask_path}')
            #     continue
            
            # Construct hawor file path
            hawor_path = os.path.join(hawor_dir, rel_path, base_name, 'hawor_mano_output.hdf5')
            if not os.path.exists(hawor_path):
                print(f'Hawor file not found: {hawor_path}')
                continue
            
            # Construct output path
            output_path = os.path.join(output_dir, rel_path, file)
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            
            # # Read mask
            # mask = np.load(mask_path)
            
            
            # Read hawor data
            with h5py.File(hawor_path, 'r') as hawor_f:
                c2w_R = hawor_f['R_c2w_sla_all'][:] if 'R_c2w_sla_all' in hawor_f else None
                betas = hawor_f['pred_betas'][:] if 'pred_betas' in hawor_f else None
                hand_pose = hawor_f['pred_hand_pose'][:] if 'pred_hand_pose' in hawor_f else None
                hand_rot = hawor_f['pred_rot'][:] if 'pred_rot' in hawor_f else None
                hand_trans = hawor_f['pred_trans'][:] if 'pred_trans' in hawor_f else None
                hand_valid = hawor_f['pred_valid'][:] if 'pred_valid' in hawor_f else None
                c2w_t = hawor_f['t_c2w_sla_all'][:] if 't_c2w_sla_all' in hawor_f else None
            
            # Create new HDF5 file, copy original contents, and add new data
            with h5py.File(output_path, 'w') as out_f:
                # Copy all keys from original HDF5
                with h5py.File(original_path, 'r') as orig_f:
                    for key in orig_f.keys():
                        orig_f.copy(key, out_f)
                
                # Add new datasets
                # out_f.create_dataset('mask', data=mask)
                if c2w_R is not None:
                    out_f.create_dataset('c2w_R', data=c2w_R)
                if betas is not None:
                    out_f.create_dataset('hand_betas', data=betas)
                if hand_pose is not None:
                    out_f.create_dataset('hand_pose', data=hand_pose)
                if hand_rot is not None:
                    out_f.create_dataset('hand_rot', data=hand_rot)
                if hand_trans is not None:
                    out_f.create_dataset('hand_trans', data=hand_trans)
                if hand_valid is not None:
                    out_f.create_dataset('hand_valid', data=hand_valid)
                if c2w_t is not None:
                    out_f.create_dataset('c2w_t', data=c2w_t)
            
            print(f'Processed and saved: {output_path}')




