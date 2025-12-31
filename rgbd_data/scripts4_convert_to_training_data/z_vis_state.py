import h5py
import numpy as np
import matplotlib.pyplot as plt

# Specify the file path
file_path = '/data/Project/videopolicy/rgbd_data/single_finger/index/data_dp3/test/0.hdf5'

# Open the HDF5 file and read the 'state' dataset
with h5py.File(file_path, 'r') as f:
    if 'state' in f:
        state = np.array(f['state'])
        print(f"Shape of 'state': {state.shape}")  # Optional: Check dimensions
    else:
        raise KeyError("'state' dataset not found in the file.")

# Plot each column as a line (assuming rows are indices/time, columns are features)
plt.plot(state)
plt.title('State Lines (n x m)')
plt.xlabel('Index (n dimension)')
plt.ylabel('Value')
if state.ndim == 2:
    plt.legend([f'Feature {i+1}' for i in range(state.shape[1])], loc='best')
else:
    plt.legend(['State'])
plt.grid(True)
plt.show()