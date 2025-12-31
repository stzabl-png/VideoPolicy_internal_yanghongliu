import h5py

# Path to the HDF5 file
file_path = '/data/Project/videopolicy/robot_data/data/test/0.hdf5'

# Open the file in read-write mode
with h5py.File(file_path, 'r+') as f:
    # Rename teach_joints to state
    if 'teach_joints' in f:
        f['state'] = f['teach_joints'][:]
        del f['teach_joints']
    
    # Rename replay_joints to action
    if 'replay_joints' in f:
        f['action'] = f['replay_joints'][:]
        del f['replay_joints']

print("Renaming completed.")