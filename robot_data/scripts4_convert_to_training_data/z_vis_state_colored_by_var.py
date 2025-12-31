import h5py
import numpy as np
import matplotlib.pyplot as plt

# Specify the file path
file_path = '/data/Project/videopolicy/robot_data/data_dp3/test/0.hdf5'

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

alphas = np.clip(alphas, 0, 1)

# Plot each column as a line with same color, alpha based on variance
# for i in range(state.shape[1]):
#     plt.plot(state[:, i], color='blue', alpha=alphas[i], label=f'Dimension {i}')

for i in range(state.shape[1]):
    plt.plot(state[:, i], color='blue', alpha=1, label=f'Dimension {i}')

plt.title('State Lines (n x m)')
plt.xlabel('Index (n dimension)')
plt.ylabel('Value')
plt.legend(loc='best')
plt.grid(True)
plt.show()


sorted_indices = np.argsort(vars)[::-1]
print(sorted_indices)
