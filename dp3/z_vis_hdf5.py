#!/usr/bin/env python3
"""
Quick viewer for an RGB image stored in an HDF5 file under the key 'top_cam'.
Usage:
    python vis_hdf5.py /home/descfly/zhangjiayuan/Project/DexKnotVLA/baseline/3D-Diffusion-Policy/data_replay/knot/hdf5/bag1/0.hdf5
"""

import sys
import h5py
import numpy as np
import matplotlib.pyplot as plt

def show_top_cam(h5_path: str, key: str = "top_camera") -> None:
    """Load and display the RGB image stored under the given key."""
    try:
        with h5py.File(h5_path, "r") as f:
            if key not in f:
                raise KeyError(f"Key '{key}' not found in {h5_path}")
            img = f[key][()]  # [()] forces a NumPy array
    except Exception as e:
        print(f"Error loading HDF5: {e}")
        sys.exit(1)

    # Ensure we have an 8-bit RGB image
    if img.dtype != np.uint8:
        img = img.astype(np.uint8)

 
    plt.imshow(img[0,:,:])
    plt.title(f"{key} from {h5_path}")
    plt.axis("off")
    plt.show()

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python vis_hdf5.py <h5_path>")
        sys.exit(1)
    show_top_cam(sys.argv[1])