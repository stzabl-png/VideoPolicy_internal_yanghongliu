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

Now I need you to write a function dex2mano that converts 6DoF dex data (6D array) to MANO hand_pose (45D array). Note that there are many parameters you dont have, you just fill in the most natural values. 

Conversely, you also need to write a function mano2dex that converts MANO hand_pose (45D array) to 6DoF dex data (6D array).

The left hand and right hand should be unified in your functions.

The MANO obtained by Hawar is in axis angle. 

'''


'''
Use single angle to represent finger joint rotation instead of 3 dimensional aa.
This is works on real robot, but it is actually wrong. For thumb, when you change one of the entries in aa, it will rotate around wrist frame, which is not aligned with the realistic joint rotation axis.
'''


import numpy as np


normalization_factor = np.pi / 2 

def mano2dex(mano_pose):
    """
    Converts MANO hand_pose (..., 45) to 6DoF dex data (..., 6).
    Normalizes by scaling with max ranges (no clipping).
    """
    # correct
    # Thumb rotation: norm of CMC (36:39)
    thumb_rot =  mano_pose[..., 36] / normalization_factor

    # Thumb bend: average norms of MCP (39:42) and IP (42:45)
    thumb_ip = mano_pose[..., 44]
    thumb_bend = 1+np.mean(np.stack([thumb_ip], axis=0), axis=0) / normalization_factor
    
    # Index bend: average norms of MCP (0:3), PIP (3:6), DIP (6:9)
    index_mcp = mano_pose[..., 2]
    index_pip = mano_pose[..., 5]
    index_bend = 1+np.mean(np.stack([index_mcp, index_pip], axis=0), axis=0) / normalization_factor

    # Middle bend: average norms of MCP (9:12), PIP (12:15), DIP (15:18)
    middle_mcp = mano_pose[..., 11]
    middle_pip = mano_pose[..., 14]
    middle_bend = 1+np.mean(np.stack([middle_mcp, middle_pip], axis=0), axis=0) / normalization_factor

    ring_mcp = mano_pose[..., 29]
    ring_pip = mano_pose[..., 32]
    ring_bend = 1+np.mean(np.stack([ring_mcp, ring_pip], axis=0), axis=0) / normalization_factor

    pinky_mcp = mano_pose[..., 20]
    pinky_pip = mano_pose[..., 23]
    pinky_bend = 1+np.mean(np.stack([pinky_mcp, pinky_pip], axis=0), axis=0) / normalization_factor

    dex = np.stack([thumb_bend, index_bend, middle_bend, ring_bend, pinky_bend, thumb_rot], axis=-1)
    
    # dex[0] += 0.1
    print(dex)
    return dex

def dex2mano(dex):
    """
    Converts 6DoF dex data (..., 6) to MANO hand_pose (..., 45).
    Unnormalizes and distributes to joints, setting natural values (0) for unused components.
    """
    shape = dex.shape[:-1]
    mano_pose = np.zeros(list(shape) + [45])
    f = normalization_factor

    # Thumb rotation
    mano_pose[..., 36] = dex[..., 5] * f
    mano_pose[..., 37] = 0
    mano_pose[..., 38] = 0

    # Thumb bend
    for i in [39, 42]:
        mano_pose[..., i] = dex[..., 0] * f
        mano_pose[..., i + 1] = 0
        mano_pose[..., i + 2] = 0

    # Index bend
    for i in [0, 3, 6]:
        mano_pose[..., i] = dex[..., 1] * f
        mano_pose[..., i + 1] = 0
        mano_pose[..., i + 2] = 0

    # Middle bend
    for i in [9, 12, 15]:
        mano_pose[..., i] = dex[..., 2] * f
        mano_pose[..., i + 1] = 0
        mano_pose[..., i + 2] = 0

    # Ring bend
    for i in [27, 30, 33]:
        mano_pose[..., i] = dex[..., 3] * f
        mano_pose[..., i + 1] = 0
        mano_pose[..., i + 2] = 0

    # Pinky bend
    for i in [18, 21, 24]:
        mano_pose[..., i] = dex[..., 4] * f
        mano_pose[..., i + 1] = 0
        mano_pose[..., i + 2] = 0

    return mano_pose