import pyrealsense2 as rs
import numpy as np

# Configure and start pipeline
pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)

profile = pipeline.start(config)

def intrinsics_to_K_matrix(intrinsics):
    """Convert RealSense intrinsics to camera K matrix"""
    K = np.array([
        [intrinsics.fx, 0, intrinsics.ppx],
        [0, intrinsics.fy, intrinsics.ppy],
        [0, 0, 1]
    ])
    return K

# Get color camera K matrix
color_profile = profile.get_stream(rs.stream.color)
color_intrinsics = color_profile.as_video_stream_profile().get_intrinsics()
cam_K_color = intrinsics_to_K_matrix(color_intrinsics)

print("Color Camera K Matrix:")
print(cam_K_color)

# Get depth camera K matrix
depth_profile = profile.get_stream(rs.stream.depth)
depth_intrinsics = depth_profile.as_video_stream_profile().get_intrinsics()
cam_K_depth = intrinsics_to_K_matrix(depth_intrinsics)

print("\nDepth Camera K Matrix:")
print(cam_K_depth)

pipeline.stop()

np.savetxt('cam_K.txt', cam_K_color, fmt='%.8f')



# Color Camera K Matrix:
# [[433.57391357   0.         316.28076172]
#  [  0.         433.28555298 239.84820557]
#  [  0.           0.           1.        ]]

# Depth Camera K Matrix:
# [[390.287323     0.         319.0730896 ]
#  [  0.         390.287323   240.74984741]
#  [  0.           0.           1.        ]]