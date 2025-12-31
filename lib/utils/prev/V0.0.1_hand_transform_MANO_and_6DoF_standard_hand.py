'''
print(hand_rot.shape)
print(hand_trans.shape)
print(hand_pose.shape)
print(hand_betas.shape)
# (135, 2, 3)
# (135, 2, 3)
# (135, 2, 45)
# (135, 2, 10)

These are MANO parameters got by Hawor. 

I have a 6DoF dexterous hand. The 0 1 2 3 4 dimensions are the level of bending, with 0 means no bend and 1 means bend to the max level. 5 dimension means the rotation of thumb w.r.t. index, 0 means no rotation and the hand is flat and 1 means thumb is rotated to the max level. Note that all dims in dex range from 0 to 1!

Now I need you to write a function dex2mano that converts 6DoF dex data (6D array) to MANO hand_pose (45D array). Note that there are many parameters you dont have, you just fill in the most natural values. Also, since 6DoF dex hand use 1 DoF to represent the bending of a finger with multiple joints, you need to distribute the dex joint to each MANO degree on the same finger (e.g., if there are two joints in MANO, you may divide the joint in dex to the two joints).     

Conversely, you also need to write a function mano2dex that converts MANO hand_pose (45D array) to 6DoF dex data (6D array). You need to give up non-relevent joints, and add the joints of each finger to one DoF, and normalize to 0~1.

Remember to normalize and unnormalize the data. You must normalize range of dex to 0~1!!! (not clip, but normalize)

The left hand and right hand should be unified in your functions.

If I convert the dex hand to MANO and then convert to dex hand again, the result should be exactly same.

The MANO obtained by Hawar is likely in axis angle (3 values for one joint, you need to get the abs angle by calculating the norm of this 3 group). 


You may look up Hawor carefully to inspect how 45 dimensions in hand_pose is saved (the order of dimensions matters).

    
'''



import numpy as np


normalization_factor = np.pi / 2 * (2/3)

def mano2dex(mano_pose):
    """
    Converts MANO hand_pose (..., 45) to 6DoF dex data (..., 6).
    Normalizes by scaling with max ranges (no clipping).
    """
    # correct
    # Thumb rotation: norm of CMC (36:39)
    thumb_rot = np.linalg.norm(mano_pose[..., 36:39], axis=-1) / normalization_factor

    # Thumb bend: average norms of MCP (39:42) and IP (42:45)
    thumb_mcp_norm = np.linalg.norm(mano_pose[..., 39:42], axis=-1)
    thumb_ip_norm = np.linalg.norm(mano_pose[..., 42:45], axis=-1)
    thumb_bend = np.mean(np.stack([thumb_mcp_norm, thumb_ip_norm], axis=0), axis=0) / normalization_factor
    
    # Index bend: average norms of MCP (0:3), PIP (3:6), DIP (6:9)
    index_mcp_norm = np.linalg.norm(mano_pose[..., 0:3], axis=-1)
    index_pip_norm = np.linalg.norm(mano_pose[..., 3:6], axis=-1)
    index_dip_norm = np.linalg.norm(mano_pose[..., 6:9], axis=-1)
    index_bend = np.mean(np.stack([index_mcp_norm, index_pip_norm, index_dip_norm], axis=0), axis=0) / normalization_factor

    # Middle bend: average norms of MCP (9:12), PIP (12:15), DIP (15:18)
    middle_mcp_norm = np.linalg.norm(mano_pose[..., 9:12], axis=-1)
    middle_pip_norm = np.linalg.norm(mano_pose[..., 12:15], axis=-1)
    middle_dip_norm = np.linalg.norm(mano_pose[..., 15:18], axis=-1)
    middle_bend = np.mean(np.stack([middle_mcp_norm, middle_pip_norm, middle_dip_norm], axis=0), axis=0) / normalization_factor

    # Ring bend: average norms of MCP (18:21), PIP (21:24), DIP (24:27)
    ring_mcp_norm = np.linalg.norm(mano_pose[..., 18:21], axis=-1)
    ring_pip_norm = np.linalg.norm(mano_pose[..., 21:24], axis=-1)
    ring_dip_norm = np.linalg.norm(mano_pose[..., 24:27], axis=-1)
    ring_bend = np.mean(np.stack([ring_mcp_norm, ring_pip_norm, ring_dip_norm], axis=0), axis=0) / normalization_factor

    # Pinky bend: average norms of MCP (27:30), PIP (30:33), DIP (33:36)
    pinky_mcp_norm = np.linalg.norm(mano_pose[..., 27:30], axis=-1)
    pinky_pip_norm = np.linalg.norm(mano_pose[..., 30:33], axis=-1)
    pinky_dip_norm = np.linalg.norm(mano_pose[..., 33:36], axis=-1)
    pinky_bend = np.mean(np.stack([pinky_mcp_norm, pinky_pip_norm, pinky_dip_norm], axis=0), axis=0) / normalization_factor

    dex = np.stack([thumb_bend, index_bend, middle_bend, ring_bend, pinky_bend, thumb_rot], axis=-1)
    
    dex = np.ones(dex.shape) - dex
    dex[0] += 0.1
    return dex

def dex2mano(dex):
    """
    Converts 6DoF dex data (..., 6) to MANO hand_pose (..., 45).
    Unnormalizes and distributes to joints, setting natural values (0) for unused components.
    """
    shape = dex.shape[:-1]
    mano_pose = np.zeros(list(shape) + [45])

    # Thumb rotation: dex[..., 5] to CMC (36:39) as [dex* f, 0, 0]
    mano_pose[..., 36] = dex[..., 5] * normalization_factor
    mano_pose[..., 37] = 0
    mano_pose[..., 38] = 0

    # Thumb bend: dex[..., 0] to MCP (39:42) and IP (42:45) each as [dex* f, 0, 0]
    for i in [39, 42]:
        mano_pose[..., i] = dex[..., 0] * normalization_factor
        mano_pose[..., i + 1] = 0
        mano_pose[..., i + 2] = 0

    # Index bend: dex[..., 1] to MCP (0:3), PIP (3:6), DIP (6:9) each as [dex* f, 0, 0]
    for i in [0, 3, 6]:
        mano_pose[..., i] = dex[..., 1] * normalization_factor
        mano_pose[..., i + 1] = 0
        mano_pose[..., i + 2] = 0

    # Middle bend: dex[..., 2] to MCP (9:12), PIP (12:15), DIP (15:18)
    for i in [9, 12, 15]:
        mano_pose[..., i] = dex[..., 2] * normalization_factor
        mano_pose[..., i + 1] = 0
        mano_pose[..., i + 2] = 0

    # Ring bend: dex[..., 3] to MCP (18:21), PIP (21:24), DIP (24:27)
    for i in [18, 21, 24]:
        mano_pose[..., i] = dex[..., 3] * normalization_factor
        mano_pose[..., i + 1] = 0
        mano_pose[..., i + 2] = 0

    # Pinky bend: dex[..., 4] to MCP (27:30), PIP (30:33), DIP (33:36)
    for i in [27, 30, 33]:
        mano_pose[..., i] = dex[..., 4] * normalization_factor
        mano_pose[..., i + 1] = 0
        mano_pose[..., i + 2] = 0

    return mano_pose