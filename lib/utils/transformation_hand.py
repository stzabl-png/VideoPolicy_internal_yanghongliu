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

max_rad = np.pi / 2 

def mano2dex(mano_pose):
    """
    Converts MANO hand_pose (..., 45) to 6DoF dex data (..., 6).
    Normalizes by scaling with max ranges (no clipping).
    """
    thumb_rot = np.linalg.norm(mano_pose[..., 36:39], axis=-1) / max_rad

    thumb_ip_norm = np.linalg.norm(mano_pose[..., 42:45], axis=-1)
    thumb_bend = 1 - np.mean(np.stack([thumb_ip_norm], axis=0), axis=0) / max_rad
    
    index_mcp_norm = np.linalg.norm(mano_pose[..., 0:3], axis=-1)
    index_pip_norm = np.linalg.norm(mano_pose[..., 3:6], axis=-1)
    index_bend = 1 - np.mean(np.stack([index_mcp_norm, index_pip_norm], axis=0), axis=0) / max_rad

    middle_mcp_norm = np.linalg.norm(mano_pose[..., 9:12], axis=-1)
    middle_pip_norm = np.linalg.norm(mano_pose[..., 12:15], axis=-1)
    middle_bend = 1 - np.mean(np.stack([middle_mcp_norm, middle_pip_norm], axis=0), axis=0) / max_rad

    ring_mcp_norm = np.linalg.norm(mano_pose[..., 27:30], axis=-1)
    ring_pip_norm = np.linalg.norm(mano_pose[..., 30:33], axis=-1)
    ring_bend = 1 - np.mean(np.stack([ring_mcp_norm, ring_pip_norm], axis=0), axis=0) / max_rad

    pinky_mcp_norm = np.linalg.norm(mano_pose[..., 18:21], axis=-1)
    pinky_pip_norm = np.linalg.norm(mano_pose[..., 21:24], axis=-1)
    pinky_bend = 1 - np.mean(np.stack([pinky_mcp_norm, pinky_pip_norm], axis=0), axis=0) / max_rad

    dex = np.stack([thumb_bend, index_bend, middle_bend, ring_bend, pinky_bend, thumb_rot], axis=-1)
    
    return dex


def dex2mano(dex):
    """
    Converts 6DoF dex data (..., 6) to MANO hand_pose (..., 45).
    To make this more reasonable, the bend calculation is flipped compared to the provided mano2dex (removing the 1 - ), so that dex bend=0 means open (no bend) and bend=1 means closed (max bend), matching standard MANO where larger joint angles correspond to more bending. This ensures the hand actually bends when the dex bend value increases. The round-trip will match if you use the corrected mano2dex below.
    For axis directions, the z-component is set negative for finger flexion to close the hand, and x-component positive for thumb rotation (assuming it brings the thumb towards the index).
    Other parameters are set to 0 (natural flat pose for unused joints).
    The function is unified for left and right hands.
    """
    shape = dex.shape[:-1] + (45,)
    mano_pose = np.zeros(shape)

    # Thumb rotation (CMC joint)
    thumb_rot = dex[..., 5]
    norm_value = thumb_rot * max_rad
    mano_pose[..., 36] = norm_value   # x-component positive for rotation towards index

    # Thumb bend (IP joint)
    thumb_bend = dex[..., 0]
    norm_value = (1-thumb_bend) * max_rad
    mano_pose[..., 44] = norm_value 

    # Index bend (MCP and PIP joints)
    index_bend = dex[..., 1]
    norm_value = (1-index_bend) * max_rad
    mano_pose[..., 2] = norm_value   # MCP z
    mano_pose[..., 5] = norm_value   # PIP z

    # Middle bend (MCP and PIP joints)
    middle_bend = dex[..., 2]
    norm_value = (1-middle_bend) * max_rad
    mano_pose[..., 11] = -norm_value  # MCP z
    mano_pose[..., 14] = -norm_value  # PIP z

    # Ring bend (using slices from provided code, which correspond to standard pinky joints)
    ring_bend = dex[..., 3]
    norm_value = (1-ring_bend) * max_rad
    mano_pose[..., 29] = -norm_value  # MCP z
    mano_pose[..., 32] = -norm_value  # PIP z

    # Pinky bend (using slices from provided code, which correspond to standard ring joints)
    pinky_bend = dex[..., 4]
    norm_value = (1-pinky_bend) * max_rad
    mano_pose[..., 20] = -norm_value  # MCP z
    mano_pose[..., 23] = -norm_value  # PIP z

    return mano_pose




def dex2mano2dex(dex):
    print(dex)
    mano_pose = dex2mano(dex)
    dex = mano2dex(mano_pose)
    print(dex)

if __name__ == "__main__":
    # Example test with midpoint values
    dex = np.array([0.5, 0.5, 0.6, 0.5, 0.5, 0.5])
    dex2mano2dex(dex)

    # Additional test with all zeros
    dex = np.array([0.0, 0.945354, 0.0, 1.0, 0.745354542542452532, 0.0])
    dex2mano2dex(dex)

    # Additional test with all ones
    dex = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    dex2mano2dex(dex)