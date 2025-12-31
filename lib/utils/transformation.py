import torch
import numpy as np



def angle_axis_to_quaternion(angle_axis):
    """
    This function is borrowed from https://github.com/kornia/kornia
    Convert angle axis to quaternion in WXYZ order
    :param angle_axis (*, 3)
    :returns quaternion (*, 4) WXYZ order
    """

    if isinstance(angle_axis, np.ndarray):
        data_type = 'np'
    else:
        data_type = 'torch'
    
    if data_type == 'np':
        angle_axis = torch.from_numpy(angle_axis)
            
    theta_sq = torch.sum(angle_axis**2, dim=-1, keepdim=True)  # (*, 1)
    # need to handle the zero rotation case
    valid = theta_sq > 0
    theta = torch.sqrt(theta_sq)
    half_theta = 0.5 * theta
    ones = torch.ones_like(half_theta)
    # fill zero with the limit of sin ax / x -> a
    k = torch.where(valid, torch.sin(half_theta) / theta, 0.5 * ones)
    w = torch.where(valid, torch.cos(half_theta), ones)
    quat = torch.cat([w, k * angle_axis], dim=-1)

    if data_type == 'np':  # torch to np
        quat = quat.numpy()
    return quat

# WXYZ
def quaternion_to_angle_axis(quaternion):
    """
    This function is borrowed from https://github.com/kornia/kornia

    Convert quaternion vector to angle axis of rotation.
    Adapted from ceres C++ library: ceres-solver/include/ceres/rotation.h

    :param quaternion (*, 4) expects WXYZ
    :returns angle_axis (*, 3)
    """


    if isinstance(quaternion, np.ndarray):
        data_type = 'np'
    else:
        data_type = 'torch'

    if data_type == 'np':
        quaternion = torch.from_numpy(quaternion)

    # unpack input and compute conversion
    q1 = quaternion[..., 1]
    q2 = quaternion[..., 2]
    q3 = quaternion[..., 3]
    sin_squared_theta = q1 * q1 + q2 * q2 + q3 * q3

    sin_theta = torch.sqrt(sin_squared_theta)
    cos_theta = quaternion[..., 0]
    two_theta = 2.0 * torch.where(
        cos_theta < 0.0,
        torch.atan2(-sin_theta, -cos_theta),
        torch.atan2(sin_theta, cos_theta),
    )

    k_pos = two_theta / sin_theta
    k_neg = 2.0 * torch.ones_like(sin_theta)
    k = torch.where(sin_squared_theta > 0.0, k_pos, k_neg)

    angle_axis = torch.zeros_like(quaternion)[..., :3]
    angle_axis[..., 0] += q1 * k
    angle_axis[..., 1] += q2 * k
    angle_axis[..., 2] += q3 * k

    if data_type == 'np':  # torch to np
        angle_axis = angle_axis.numpy()
    return angle_axis




def euler_to_quaternion(euler):
    """
    Convert Euler angles (rx, ry, rz) in radians (roll around X, pitch around Y, yaw around Z)
    to a quaternion in WXYZ order. This uses the ZYX intrinsic Tait-Bryan convention,
    which is standard for roll-pitch-yaw to quaternion conversions.

    :param rx: Rotation around X-axis (roll) in radians.
    :param ry: Rotation around Y-axis (pitch) in radians.
    :param rz: Rotation around Z-axis (yaw) in radians.
    :return: np.array of shape (4,) representing the quaternion [w, x, y, z].
    """
    rx = euler[0]
    ry = euler[1]
    rz = euler[2]
    # Half angles
    cr = np.cos(rx / 2)
    sr = np.sin(rx / 2)
    cp = np.cos(ry / 2)
    sp = np.sin(ry / 2)
    cy = np.cos(rz / 2)
    sy = np.sin(rz / 2)

    # Quaternion components
    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy

    quat = np.array([w, x, y, z])
    quat /= np.linalg.norm(quat)  # Normalize to unit quaternion

    return quat

def quaternion_to_euler(quat):
    """
    Convert a quaternion [w, x, y, z] to Euler angles (rx, ry, rz) in radians
    (roll around X, pitch around Y, yaw around Z). This uses the ZYX intrinsic
    Tait-Bryan convention. Note: This may suffer from gimbal lock when ry approaches ±π/2.

    :param quat: np.array of shape (4,) representing the quaternion [w, x, y, z].
    :return: np.array of shape (3,) representing [rx, ry, rz].
    """
    w, x, y, z = quat / np.linalg.norm(quat)  # Normalize

    # Roll (rx)
    sinr_cosp = 2 * (w * x + y * z)
    cosr_cosp = 1 - 2 * (x**2 + y**2)
    rx = np.arctan2(sinr_cosp, cosr_cosp)

    # Pitch (ry) - using arcsin
    sinp = 2 * (w * y - z * x)
    if np.abs(sinp) >= 1:
        ry = np.sign(sinp) * np.pi / 2  # Use ±π/2 if out of range (gimbal lock)
    else:
        ry = np.arcsin(sinp)

    # Yaw (rz)
    siny_cosp = 2 * (w * z + x * y)
    cosy_cosp = 1 - 2 * (y**2 + z**2)
    rz = np.arctan2(siny_cosp, cosy_cosp)

    return np.array([rx, ry, rz])

# Example usage:
# euler = np.deg2rad([90, 0, 0])  # 90 degrees roll, 0 pitch, 0 yaw
# quat = euler_to_quaternion(*euler)
# print("Quaternion:", quat)  # Should be approx [0.707, 0.707, 0, 0]
# recovered_euler = quaternion_to_euler(quat)
# print("Recovered Euler (degrees):", np.rad2deg(recovered_euler))  # Should be [90, 0, 0]





def quaternion_to_matrix(position, quaternion):
    """
    Convert position [x, y, z] and quaternion [w, x, y, z] to a 4x4 transformation matrix.
    
    Steps:
    1. Normalize the quaternion to ensure unit length.
    2. Compute the 3x3 rotation matrix from the quaternion using the standard conversion formula.
    3. Construct the 4x4 matrix by placing the rotation in the upper-left 3x3, position in the translation column, and [0,0,0,1] in the bottom row.
    """
    position = np.array(position)
    q = np.array(quaternion) / np.linalg.norm(quaternion)
    w, x, y, z = q
    rot = np.array([
        [1 - 2*y**2 - 2*z**2, 2*x*y - 2*z*w, 2*x*z + 2*y*w],
        [2*x*y + 2*z*w, 1 - 2*x**2 - 2*z**2, 2*y*z - 2*x*w],
        [2*x*z - 2*y*w, 2*y*z + 2*x*w, 1 - 2*x**2 - 2*y**2]
    ])
    matrix = np.eye(4)
    matrix[:3, :3] = rot
    matrix[:3, 3] = position
    return matrix

def matrix_to_quaternion(matrix):
    """
    Convert a 4x4 transformation matrix to position [x, y, z] and quaternion [w, x, y, z].
    
    Steps:
    1. Extract the translation vector from the matrix's fourth column (positions 0:3, 3).
    2. Extract the 3x3 rotation matrix from the upper-left.
    3. Compute the quaternion from the rotation matrix using the trace-based algorithm, handling different cases for numerical stability.
    4. Normalize the resulting quaternion.
    """
    matrix = np.array(matrix)
    position = matrix[:3, 3]
    rot = matrix[:3, :3]
    trace = np.trace(rot)
    if trace > 0:
        s = 0.5 / np.sqrt(trace + 1.0)
        w = 0.25 / s
        x = (rot[2, 1] - rot[1, 2]) * s
        y = (rot[0, 2] - rot[2, 0]) * s
        z = (rot[1, 0] - rot[0, 1]) * s
    else:
        if rot[0, 0] > rot[1, 1] and rot[0, 0] > rot[2, 2]:
            s = 2.0 * np.sqrt(1.0 + rot[0, 0] - rot[1, 1] - rot[2, 2])
            w = (rot[2, 1] - rot[1, 2]) / s
            x = 0.25 * s
            y = (rot[0, 1] + rot[1, 0]) / s
            z = (rot[0, 2] + rot[2, 0]) / s
        elif rot[1, 1] > rot[2, 2]:
            s = 2.0 * np.sqrt(1.0 + rot[1, 1] - rot[0, 0] - rot[2, 2])
            w = (rot[0, 2] - rot[2, 0]) / s
            x = (rot[0, 1] + rot[1, 0]) / s
            y = 0.25 * s
            z = (rot[1, 2] + rot[2, 1]) / s
        else:
            s = 2.0 * np.sqrt(1.0 + rot[2, 2] - rot[0, 0] - rot[1, 1])
            w = (rot[1, 0] - rot[0, 1]) / s
            x = (rot[0, 2] + rot[2, 0]) / s
            y = (rot[1, 2] + rot[2, 1]) / s
            z = 0.25 * s
    quaternion = np.array([w, x, y, z])
    quaternion /= np.linalg.norm(quaternion)
    return position, quaternion


def get_inverse_transformation(base_to_cam):
    """
    Computes the inverse of a 4x4 transformation matrix.
    
    Parameters:
    base_to_cam (np.ndarray): 4x4 transformation matrix from base to camera.
    
    Returns:
    np.ndarray: 4x4 inverse transformation matrix (from camera to base).
    """
    # Check if the input is a 4x4 matrix
    if base_to_cam.shape != (4, 4):
        raise ValueError("Input must be a 4x4 matrix.")
    
    # Compute the inverse using numpy
    cam_to_base = np.linalg.inv(base_to_cam)
    
    return cam_to_base

# Example usage:
# base_to_cam = np.array([[1, 0, 0, 0],
#                         [0, 1, 0, 0],
#                         [0, 0, 1, 0],
#                         [0, 0, 0, 1]])
# inverse = get_inverse_transformation(base_to_cam)
# print(inverse)


#----------------
# when you transfer from cam frame to robot frame, this will be added to the base 
# realman_trans_hawor2realman = np.array([0, 0, 0])
# realman_rot_hawor2realman = np.array([0, 0, 0, 0])

# this works well
realman_trans_hawor2realman = np.array([-0.1, -0.05, 0])
realman_rot_hawor2realman = np.array([-0.15006274, 0.13978512, -0.0667426, 0.00451448])



def transform_realman2hawor(xyz_wxyz_base_frame, coord_transform_base2cam):
    pos  = xyz_wxyz_base_frame[:3]
    quat = xyz_wxyz_base_frame[3:]

    xyz_wxyz_base_frame[:3] -= realman_trans_hawor2realman
    xyz_wxyz_base_frame[3:] -= realman_rot_hawor2realman

    mat = quaternion_to_matrix(pos, quat)
    new_mat = coord_transform_base2cam @ mat

    permutation_matrix = np.array([
        [0, 1, 0],  # Original x (column 1) becomes new z (column 3)
        [0, 0, 1],  # Original y (column 2) becomes new x (column 1)
        [1, 0, 0]   # Original z (column 3) becomes new y (column 2)
    ])
    new_mat[:3,:3] = new_mat[:3,:3] @ permutation_matrix

    new_pos, new_quat = matrix_to_quaternion(new_mat)
    xyz_wxyz_cam_frame = np.zeros(xyz_wxyz_base_frame.shape)
    xyz_wxyz_cam_frame[:3] = new_pos
    xyz_wxyz_cam_frame[3:] = new_quat

    return xyz_wxyz_cam_frame


def transform_hawor2realman(xyz_wxyz_cam_frame, coord_transform_cam2base):
    pos  = xyz_wxyz_cam_frame[:3]
    quat = xyz_wxyz_cam_frame[3:]
    mat = quaternion_to_matrix(pos, quat)
    new_mat = coord_transform_cam2base @ mat

    permutation_matrix = np.array([
        [0, 0, 1],  # Original x (column 1) becomes new z (column 3)
        [1, 0, 0],  # Original y (column 2) becomes new x (column 1)
        [0, 1, 0]   # Original z (column 3) becomes new y (column 2)
    ])
    new_mat[:3,:3] = new_mat[:3,:3] @ permutation_matrix

    new_pos, new_quat = matrix_to_quaternion(new_mat)
    xyz_wxyz_base_frame = np.zeros(xyz_wxyz_cam_frame.shape)
    xyz_wxyz_base_frame[:3] = new_pos
    xyz_wxyz_base_frame[3:] = new_quat

    xyz_wxyz_base_frame[:3] += realman_trans_hawor2realman
    xyz_wxyz_base_frame[3:] += realman_rot_hawor2realman
    return xyz_wxyz_base_frame



def plot_frame(xyz_wxyz):
    import matplotlib.pyplot as plt
    # Select first frame for plotting (extend to a loop or animation if needed for all 135 frames)
    trans = xyz_wxyz[:3]
    quat = xyz_wxyz[3:]
    rot_mat = quaternion_to_matrix(trans, quat)[:3,:3]

    # Plot setup
    import open3d as o3d

    # World coordinates (bigger, e.g., scale 0.5m assuming units are in meters)
    world_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.5, origin=[0, 0, 0])

    # Left hand coordinates (smaller, e.g., scale 0.2m)
    hand_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.2)

    # Apply transformation to hand frame
    transform = np.eye(4)
    transform[:3, :3] = rot_mat
    transform[:3, 3] = trans
    hand_frame.transform(transform)

    # Create visualizer
    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name='World and Left Hand Coordinate Systems (Frame 0)', width=800, height=600)

    # Add geometries
    vis.add_geometry(world_frame)
    vis.add_geometry(hand_frame)

    # Optional: Set view to approximate Matplotlib limits and viewpoint
    # Get view control and set parameters (adjust as needed for your data)
    view_ctl = vis.get_view_control()
    view_ctl.set_lookat([0, 0, 0.5])  # Look at center
    view_ctl.set_front([0, -1, 0])    # Camera direction (adjust for desired view)
    view_ctl.set_up([0, 0, 1])        # Up direction
    view_ctl.set_zoom(0.5)            # Zoom level (smaller value zooms out)

    vis.run()
    vis.destroy_window()