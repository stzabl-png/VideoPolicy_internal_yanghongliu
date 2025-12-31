import numpy as np

# File path
file_path = "/data/Project/videopolicy/sim_data/cube/pick_and_place/train_data/data_0.npz"

try:
    # Load the NPZ file
    data = np.load(file_path)
    
    # Print all keys
    print("Keys in the NPZ file:")
    for key in data.files:
        print(f"- {key}")
    
    print(f"\nTotal keys: {len(data.files)}")
    
    # Close the file
    data.close()
    
except FileNotFoundError:
    print(f"Error: File not found at {file_path}")
except Exception as e:
    print(f"Error: {e}")