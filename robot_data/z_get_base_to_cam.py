import open3d as o3d
import numpy as np

# # head 
# translation_x = 0.1  # meters along x
# translation_y = 0.2  # meters along y
# translation_z = 0.6  # meters along z
# rotation_angle_deg = -165  # degrees around x-axis


# chest 
translation_x = 0.1  # meters along x
translation_y = 0.2  # meters along y
translation_z = 0.4  # meters along z
rotation_angle_deg = 30-180  # degrees around x-axis


# Convert angle to radians
rotation_angle_rad = np.deg2rad(rotation_angle_deg)

# Compute trigonometric values
cos_theta = np.cos(rotation_angle_rad)
sin_theta = np.sin(rotation_angle_rad)

# Define the rotation matrix around the x-axis
Rx = np.array([
    [1, 0, 0],
    [0, cos_theta, -sin_theta],
    [0, sin_theta, cos_theta]
])

# Define the translation vector (along z in world space, after rotation)
t = np.array([translation_x, translation_y, translation_z])

# Construct the 4x4 homogeneous transformation matrix
# This applies rotation first (around origin), then translation
T = np.eye(4)
T[:3, :3] = Rx
T[:3, 3] = t

# Print the matrix for reference
print("Transformation Matrix:")
print(T)


np.savetxt('robot_data/base2cam.txt', T, fmt='%.8f')



# Create base coordinate frame (smaller size)
base_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.5, origin=[0, 0, 0])

# Create transformed coordinate frame (larger size)
transformed_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.2, origin=[0, 0, 0])
transformed_frame.transform(T)

# Visualize both
vis = o3d.visualization.Visualizer()
vis.create_window()
vis.add_geometry(base_frame)
vis.add_geometry(transformed_frame)
vis.run()
vis.destroy_window()