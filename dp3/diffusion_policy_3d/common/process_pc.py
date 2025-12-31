'''
This is a pipeline for processing point cloud
from mask to pc
filter pc based on a few handcraft rules
find correspondence
'''


import torch
import torch.nn.functional as F
import open3d as o3d
import numpy as np

# train max_depth=0.9
# test max_depth=0.8
def compute_depth_mask(m_data, Z, min_depth=0.3, max_depth=1.0):
    """
    Compute a combined mask that filters points based on the original mask and a depth threshold.

    Args:
        m_data (torch.Tensor): Original mask of shape (B*T, H, W, 1), with non-zero values indicating valid points.
        Z (torch.Tensor): Depth values of shape (B*T, H, W).
        threshold (float): Maximum depth threshold in meters (default: 3.0).

    Returns:
        torch.Tensor: Combined mask of shape (B*T, H, W, 1), where values are non-zero only for points
                      that are valid in m_data and have depth <= threshold.
    """
    # Create depth mask: 1 where Z <= threshold, 0 otherwise
    m_depth = ( (Z >= min_depth) & (Z <= max_depth) ).float().unsqueeze(-1)  # Shape: (B*T, H, W, 1)
    
    # Combine with original mask
    m_data_with_depth = m_data * m_depth  # Shape: (B*T, H, W, 1)
    
    return m_data_with_depth


def filter_valid_points(pc, m_data, BT, device):
    '''
    m_data: torch.Size([B*T, H, W, 1])
    '''
    obj_pc_mask = m_data.view(BT, -1)  # Shape: (B*T, H*W)
    obj_pc_indices = obj_pc_mask.nonzero(as_tuple=False)  # Shape: (N_total, 2)
    batch_indices = obj_pc_indices[:, 0]
    pixel_indices = obj_pc_indices[:, 1]
    valid_pc_list = []
    for i in range(BT):
        pixel_indices_batch = pixel_indices[batch_indices == i]
        n_obj_pc = pixel_indices_batch.size(0)
        if n_obj_pc == 0:
            valid_pc_list.append(torch.zeros(1, 3, device=device))
            continue
        valid_pc_batch = pc[i][pixel_indices_batch]   
        valid_pc_list.append(valid_pc_batch)
    return valid_pc_list

def remove_zero_points(pc_list, device):
    filtered_pc_list = []
    for pc_batch in pc_list:
        non_zero_mask = ~torch.all(pc_batch == 0, dim=1)  # Shape: (N_i,), True for non-zero points
        filtered_pc_batch = pc_batch[non_zero_mask]  # Shape: (N_i', 3)
        if filtered_pc_batch.size(0) == 0:  # If all points were zero
            filtered_pc_list.append(torch.zeros(1, 3, device=device))
        else:
            filtered_pc_list.append(filtered_pc_batch)
    return filtered_pc_list


def downsample(pc_list, n_sample, device):
    sampled_pcs = []
    for pc_i in pc_list:
        N_i = pc_i.shape[0]
        if N_i >= n_sample:
            indices = torch.randperm(N_i, device=device)[:n_sample]
        else:
            indices = torch.randint(0, N_i, (n_sample,), device=device)
        sampled_pc_i = pc_i[indices]  # Shape: (n_sample, 3)
        sampled_pcs.append(sampled_pc_i)
    sampled_pcs = torch.stack(sampled_pcs, dim=0)  # Shape: (B*T, n_sample, 3)
    return sampled_pcs
    


# def remove_outliers(point_cloud, k=20, alpha=2.0, mode="filter"):
#     """Remove flying points from point clouds using Statistical Outlier Removal.
    
#     Args:
#         point_cloud (torch.Tensor): Point cloud of shape (B, N, 3).
#         k (int): Number of neighbors to consider (default: 20).
#         alpha (float): Threshold multiplier (default: 2.0).
#         mode (str): 'zero' to mask outliers, 'filter' to remove them (default: 'filter').
    
#     Returns:
#         list: List of filtered point clouds if mode='filter', each of variable shape (N_i', 3).
#     """
#     B, N, _ = point_cloud.shape
#     diff = point_cloud.unsqueeze(2) - point_cloud.unsqueeze(1)  # Shape: [B, N, N, 3]
#     dist_matrix = torch.norm(diff, dim=-1)  # Shape: [B, N, N]
#     topk_dists, _ = torch.topk(dist_matrix, k=k+1, dim=-1, largest=False)
#     topk_dists = topk_dists[..., 1:]  # Shape: [B, N, k]
#     mean_dists = topk_dists.mean(dim=-1)  # Shape: [B, N]
#     mu = mean_dists.mean(dim=1)  # Shape: [B]
#     sigma = mean_dists.std(dim=1)  # Shape: [B]
#     threshold = mu + alpha * sigma  # Shape: [B]
#     threshold = threshold.view(B, 1).expand(-1, N)  # Shape: [B, N]
#     mask = mean_dists < threshold  # Shape: [B, N]
#     if mode == "filter":
#         return [point_cloud[b][mask[b]] for b in range(B)]
#     else:
#         raise ValueError(f"mode must be 'filter' for this implementation, got {mode}")


# def remove_outliers(point_cloud, k=20, alpha=2.0, mode="filter"):
def remove_outliers(point_cloud, k=100, alpha=1.0, mode="filter"):
    """Remove flying points from point clouds using Open3D's Statistical Outlier Removal.
    
    Args:
        point_cloud (torch.Tensor): Point cloud of shape (B, N, 3).
        k (int): Number of neighbors to consider (default: 20).
        alpha (float): Standard deviation ratio threshold (default: 2.0).
        mode (str): Must be 'filter' to return filtered point clouds.
    
    Returns:
        list: List of filtered point clouds, each of shape (N_i', 3).
    """
    if mode != "filter":
        raise ValueError(f"Open3D implementation only supports 'filter' mode, got {mode}")
    
    B, N, _ = point_cloud.shape
    filtered_pcs = []
    
    for b in range(B):
        # Convert tensor to numpy array (move to CPU first if needed)
        cloud_np = point_cloud[b].cpu().numpy()
        
        # Create Open3D point cloud
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(cloud_np)
        
        # Apply Open3D's statistical outlier removal
        _, ind = pcd.remove_statistical_outlier(nb_neighbors=k, std_ratio=alpha)
        
        # Get filtered points and convert back to tensor
        filtered_cloud = cloud_np[ind]
        filtered_tensor = torch.from_numpy(filtered_cloud).to(point_cloud.device)
        
        filtered_pcs.append(filtered_tensor)
    
    return filtered_pcs
 



# def find_correspondence(feature_src, feature_tar, pcd_keypoints_id_src, device):
#     '''
#     in batch
#     '''
#     batchsize=feature_tar.shape[0]
#     feature_dim=feature_tar.shape[2]
#     n_keypoints = pcd_keypoints_id_src.shape[1]
#     # print(batchsize)
#     # print(feature_dim)
#     # print(n_keypoints)
#     # 24
#     # 512
#     # 18

#     # print('pcd_keypoints_id_src...')
#     # print(pcd_keypoints_id_src)
#     # tensor([[ 0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11]], device='cuda:0')
#     # .unsqueeze(-1) to add B dim
#     query=feature_src.gather(1, pcd_keypoints_id_src.unsqueeze(-1).expand(-1,-1,feature_dim))
#     # print('query.shape')
#     # print(query.shape)
#     # print(query)
#     query=F.normalize(query,dim=-1)
#     # print(query.shape)
#     feature_tar=F.normalize(feature_tar,dim=-1)
#     # print('feature_tar.shape')
#     # print(feature_tar.shape)
#     # print(feature_tar)
#     inference=torch.zeros(batchsize, n_keypoints).to(device)
#     for i in range(batchsize):
#         inference[i]=torch.argmax(torch.sum(query[0,:,None,:]*feature_tar[i,None,:,:],dim=2),dim=1)
#         # print('inference[i]')
#         # print(inference[i])
#     return inference.to(torch.int64)


def find_correspondence(feature_src, feature_tar, pcd_keypoints_id_src, device):
    feature_src = feature_src.to(device)
    feature_tar = feature_tar.to(device)
    pcd_keypoints_id_src = pcd_keypoints_id_src.to(device)

    B = feature_tar.shape[0]
    feature_dim = feature_tar.shape[2]
    n_keypoints = pcd_keypoints_id_src.shape[1]

    # Gather the source keypoints features
    query = feature_src.gather(1, pcd_keypoints_id_src.unsqueeze(-1).expand(-1, -1, feature_dim))
    
    
    # Normalize the features
    query = F.normalize(query, dim=-1)
    # print('query----')
    # print(query.shape)
    # # torch.Size([1, 1, 512])
    # print(query)

    feature_tar = F.normalize(feature_tar, dim=-1)
    # print('feature_tar----')
    # print(feature_tar.shape)
    # print(feature_tar)
    # torch.Size([72, 4096, 512])
    # Compute batched cosine similarity using matrix multiplication
    # print('query.device-----------------------------------------')
    # print(query.device)
    # print('feature_tar.device-----------------------------------------')
    # print(feature_tar.device)

    similarity = torch.matmul(query, feature_tar.transpose(1, 2))  # Shape: (batchsize, n_keypoints, num_points_tar)
    # print('similarity----')
    # print(similarity.shape)
    # print(similarity)
    # torch.Size([72, 1, 4096])

    # Find the indices with maximum similarity
    keypoints_id = torch.argmax(similarity, dim=-1)  # Shape: (batchsize, n_keypoints)
    # print('inference----')
    # print(inference.shape)
    # # torch.Size([72, 1])
    # print(inference)


    # Extract the similarity values for the chosen indices
    keypoints_similarity = torch.gather(
        similarity, 
        dim=-1, 
        index=keypoints_id.unsqueeze(-1)  # Expand indices to match similarity dimensions
    ).squeeze(-1)  # Shape: (B, n_keypoints)

    # print('keypoints_similarity----')
    # print(keypoints_similarity.shape)
    # print(keypoints_similarity)
    return keypoints_id.to(torch.int64), keypoints_similarity

