import os
import re
import h5py
import numpy as np
import sys
# Import open3d for visualization
import open3d as o3d 

sys.path.append('/data/Project/videopolicy')
# Assuming transformation.py contains necessary utility functions, keep this
from lib.utils.transformation import * # Define base directories
base_dir = '/data/Project/videopolicy/binocular_data/'
input_dir = os.path.join(base_dir, 'data_rgbd')


# Function to check if filename is digit.hdf5
def is_valid_hdf5(filename):
    return re.match(r'^\d+\.hdf5$', filename) is not None

def get_pointcloud(depth, mask, K):
    h, w = depth.shape
    assert depth.shape == mask.shape == (h, w)
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    valid = mask.astype(bool)
    # Convert depth from mm to meters (assuming depth is in mm)
    z = depth[valid] / 1000 
    if len(z) == 0:
        return np.empty((0, 3), dtype=np.float32)
    # Back-projection to get X and Y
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
        # Pad with zeros if less than target_points
        pad = np.zeros((target_points - n, 3), dtype=np.float32) 
        return np.concatenate([xyz, pad], axis=0)
    else:
        return xyz

# --- Visualization Function ---
def visualize_point_cloud(point_cloud_np, sphere_radius=0.1):
    """
    Visualizes the point cloud and a sphere at the origin using Open3D.
    
    :param point_cloud_np: Nx3 numpy array of point coordinates.
    :param sphere_radius: Radius of the sphere to draw at the origin (in meters).
    """
    
    # 1. Create Open3D PointCloud object from the numpy array
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(point_cloud_np)
    
    # Optional: Add color (e.g., uniform gray) to the point cloud for better visibility
    # You would need to load RGB data if you want colorized points
    # pcd.colors = o3d.utility.Vector3dVector(np.zeros_like(point_cloud_np)) 

    # 2. Create the sphere at the origin
    # Create a mesh sphere
    sphere = o3d.geometry.TriangleMesh.create_sphere(radius=sphere_radius)
    # Move the sphere to the origin (it's created at the origin by default)
    # sphere.translate([0, 0, 0]) 
    # Color the sphere (e.g., red)
    sphere.paint_uniform_color([1.0, 0.0, 0.0]) 

    # 3. Create coordinate frame (optional but helpful)
    coordinate_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.2)
    
    # 4. Visualize the point cloud and the sphere
    print(f"Visualizing point cloud with {len(point_cloud_np)} points and a {sphere_radius}m sphere at the origin.")
    o3d.visualization.draw_geometries([pcd, sphere, coordinate_frame], 
                                      window_name="Point Cloud Visualization with Origin Sphere")
# ------------------------------


# Walk through input_dir to find all valid hdf5 files
for root, dirs, files in os.walk(input_dir):
    for file in files:
        if is_valid_hdf5(file):
            # Original file path
            file_path = os.path.join(root, file)
            # Relative path from input_dir
            rel_path = os.path.relpath(root, input_dir)

            with h5py.File(file_path, 'r') as orig_f:

                # Read required data
                # ... (reading of other data is kept for context, but not directly used for visualization here)
                rgb = orig_f['top_camera_rgb'][:]
                depth = orig_f['top_camera_depth'][:]

                meta = orig_f['meta']
                resolution = meta['resolution'][:]
                cam_K = meta['cam_K'][:]
                
                T, h, w = rgb.shape[:3]
                
                mask = np.ones(depth.shape)
                # Compute point clouds
                pc_list = []
                for t in range(T):
                    xyz_t = get_pointcloud(depth[t], mask[t], cam_K)
                    xyz_down = downsample_pc(xyz_t)
                    pc_list.append(xyz_down)
                
                # --- Visualization Logic Added ---
                # Check if there are any point clouds generated
                if pc_list:
                    # Visualize the point cloud for the first timestep (t=0)
                    first_pc = pc_list[0]
                    # Filter out the padding zeros if downsample_pc was used
                    valid_points = first_pc[~np.all(first_pc == 0, axis=1)] 
                    if len(valid_points) > 0:
                        visualize_point_cloud(valid_points, sphere_radius=0.1)
                    else:
                        print("No valid points to visualize in the first timestep.")
                    
                    # You might want to break after visualizing the first file 
                    # to avoid opening many visualization windows
                    # break 
                # ---------------------------------