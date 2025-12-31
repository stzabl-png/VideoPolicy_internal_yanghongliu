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

'''

These are MANO parameters got by Hawor. 

I have a 6DoF dexterous hand. The 0 1 2 3 4 dimensions are the level of bending, with 0 means no bend and 1 means bend to the max level. 5 dimension means the rotation of thumb w.r.t. index, 0 means no rotation and the hand is flat and 1 means thumb is rotated to the max level. Note that all dims in dex range from 0 to 1!

Now I need you to write a function mano2dex that converts MANO hand_pose (45D array) to 6DoF dex data (6D array). You need to give up non-relevent joints, and add the joints of each finger to one DoF, and normalize to 0~1.

If I have the vertices of the hand, can I get the bent angle of dex?
    
'''


import numpy as np
 

import numpy as np



THUMB_ROT_IDX = 0  # x-component for CMC
THUMB_ROT_SIGN = 1
'''
thumb: 40 42 43 17 14  5 36 44 38 41 21 32 24 39 35 20  2 16 23  8 18  4 26  6
index: 2  5  3  6  8 10 43 32 14 21 23  7 40 41 11 20 37 28 35 42 44 26 29 24
middle: 32 11 29 21 23 14 26 35 37  9  2 17 25 18 28  5 22 20 42  1 36 43 13 12
ring: 21 26 11 24 29 14  2 18  8  5 32 35 19 25  9 43 28 36 20 42 40  0 30 17
pinky: 18 20 21 23 32 27 24 17 29 35  2 11 19 26 42 25 28 41  8 44 43  0 40  5
'''

normalization_factor = 1

def mano2dex(mano_pose):
    """
    Converts MANO hand_pose (..., 45) to 6DoF dex data (..., 6).
    Normalizes by scaling with max ranges (no clipping).
    """
    # Thumb rotation: norm of CMC (0-2)
    thumb_rot = np.linalg.norm(mano_pose[..., 9:12], axis=-1) / 1

    # X 9:12  0:3


    thumb_mcp_norm = np.linalg.norm(mano_pose[..., [39, 40, 41]], axis=-1)  # trials that work: 39:42  42:45
    thumb_bend = np.mean(np.stack([thumb_mcp_norm], axis=-1), axis=-1) / normalization_factor

    index_mcp_norm = np.linalg.norm(mano_pose[..., [0,  1,  2] ], axis=-1)  # trials that work: 0:3 3:6 6:9   
    index_bend = np.mean(np.stack([index_mcp_norm], axis=-1), axis=-1) / normalization_factor


    middle_mcp_norm = np.linalg.norm(mano_pose[..., [9, 10, 11 ]], axis=-1)   # trials that work: 9:12  27:30  30:33
    middle_bend = np.mean(np.stack([middle_mcp_norm], axis=-1), axis=-1) / normalization_factor - 0.5

    ring_mcp_norm = np.linalg.norm(mano_pose[..., [21, 22, 23]], axis=-1)   # trials that work: 12:15
    ring_bend = np.mean(np.stack([ring_mcp_norm], axis=-1), axis=-1) / normalization_factor 

    pinky_mcp_norm = np.linalg.norm(mano_pose[..., [18, 19, 20]], axis=-1)  # trials that work: 15:18  18:21 21:24
    pinky_bend = np.mean(np.stack([pinky_mcp_norm], axis=-1), axis=-1) / normalization_factor

    dex = np.stack([thumb_bend, index_bend, middle_bend, ring_bend, pinky_bend, thumb_rot], axis=-1)
    dex = np.ones(dex.shape) - dex 
    return dex



 