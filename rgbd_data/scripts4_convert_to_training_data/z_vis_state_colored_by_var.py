import h5py
import numpy as np
import matplotlib.pyplot as plt

# Specify the file path
# file_path = '/data/Project/videopolicy/rgbd_data/single_finger/thumb/data_dp3/test/0.hdf5'
# file_path = '/data/Project/videopolicy/rgbd_data/single_finger/index/data_dp3/test/0.hdf5'
# file_path = '/data/Project/videopolicy/rgbd_data/single_finger/middle/data_dp3/test/0.hdf5'
# file_path = '/data/Project/videopolicy/rgbd_data/single_finger/ring/data_dp3/test/0.hdf5'
file_path = '/data/Project/videopolicy/rgbd_data/single_finger/pinky/data_dp3/test/0.hdf5'

# thumb: -1 0
# index: -1 0 
# middle: -1 0  
# ring: 0 1
# pinky: -1 0

# Open the HDF5 file and read the 'state' dataset
with h5py.File(file_path, 'r') as f:
    if 'state' in f:
        state = np.array(f['state'])
        state = state[:, 7:]
        print(f"Shape of 'state': {state.shape}")  # Optional: Check dimensions
    else:
        raise KeyError("'state' dataset not found in the file.")

# Assume state is 2D (n x m)
if state.ndim != 2:
    raise ValueError("State dataset must be 2D for this plotting.")

# Calculate variance for each column (feature)
vars = np.var(state, axis=0)

# Normalize variances to alpha values (0.1 to 1.0)
min_var = np.min(vars)
max_var = np.max(vars)
if max_var > min_var:
    alphas = 0.1 + 0.9 * (vars - min_var) / (max_var - min_var)
else:
    alphas = np.full_like(vars, 0.5)

# Plot each column as a line with same color, alpha based on variance
for i in range(state.shape[1]):
    plt.plot(state[:, i], color='blue', alpha=alphas[i], label=f'Dimension {i}')

plt.title('State Lines (n x m)')
plt.xlabel('Index (n dimension)')
plt.ylabel('Value')
plt.legend(loc='best')
plt.grid(True)
plt.show()


sorted_indices = np.argsort(vars)[::-1]
print(sorted_indices)

'''
thumb: 40 42 43 17 14  5 36 44 38 41 21 32 24 39 35 20  2 16 23  8 18  4 26  6
index: 2  5  3  6  8 10 43 32 14 21 23  7 40 41 11 20 37 28 35 42 44 26 29 24
middle: 32 11 29 21 23 14 26 35 37  9  2 17 25 18 28  5 22 20 42  1 36 43 13 12
ring: 21 26 11 24 29 14  2 18  8  5 32 35 19 25  9 43 28 36 20 42 40  0 30 17
pinky: 18 20 21 23 32 27 24 17 29 35  2 11 19 26 42 25 28 41  8 44 43  0 40  5



'''