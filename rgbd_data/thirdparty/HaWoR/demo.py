import argparse
import sys
import os

import torch
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import joblib
sys.path.append('rgbd_data/thirdparty/HaWoR/scripts')
from scripts.scripts_test_video.detect_track_video import detect_track_video
from scripts.scripts_test_video.hawor_video import hawor_motion_estimation, hawor_infiller
from scripts.scripts_test_video.hawor_slam import hawor_slam
from hawor.utils.process import get_mano_faces, run_mano, run_mano_left
from lib.eval_utils.custom_utils import load_slam_cam
from lib.vis.run_vis2 import run_vis2_on_video, run_vis2_on_video_cam

import h5py
import torch

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs_dir")
    parser.add_argument("--scene_name")
    parser.add_argument("--img_focal", type=float)
    parser.add_argument("--video_path", type=str, default='example/video_0.mp4')  # it has been changed to image file folder, which is more fundamental and common
    parser.add_argument("--input_type", type=str, default='file')
    parser.add_argument("--checkpoint",  type=str, default='rgbd_data/thirdparty/HaWoR/weights/hawor/checkpoints/hawor.ckpt')
    parser.add_argument("--infiller_weight",  type=str, default='rgbd_data/thirdparty/HaWoR/weights/hawor/checkpoints/infiller.pt')
    parser.add_argument("--vis_mode",  type=str, default='world', help='cam | world')
    args = parser.parse_args()

    start_idx, end_idx, output_folder, imgfiles = detect_track_video(args)
    # print(imgfiles)
    # print(output_folder)  # ./example/video_0
    # print(imgfiles)  # ['./example/video_0/extracted_images/0000.jpg', './example/video_0/extracted_images/0001.jpg',


    frame_chunks_all, img_focal = hawor_motion_estimation(args, start_idx, end_idx)
    # print(frame_chunks_all)
    # defaultdict(<class 'list'>, 
    # {0: 
    # [array([ 0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49]), 
    # array([51, 52, 53, 54, 55, 56, 57, 58, 59]), 
    # array([61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73]), 
    # array([ 78,  79,  80,  81,  82,  83,  84,  85,  86,  87,  88,  89,  90,  91,  92,  93,  94,  95,  96,  97,  98,  99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120])], 
    # 1: [array([ 0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50]), 
    # array([ 80,  81,  82,  83,  84,  85,  86,  87,  88,  89,  90,  91,  92,  93,  94,  95,  96,  97,  98,  99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110])]})


    print('img_focal========', img_focal)  # 600.0


    hawor_slam(args, start_idx, end_idx)
    slam_path = os.path.join(output_folder, f"SLAM/hawor_slam_w_scale_{start_idx}_{end_idx}.npz")

    # # load traj and scale 
    R_w2c_sla_all, t_w2c_sla_all, R_c2w_sla_all, t_c2w_sla_all = load_slam_cam(slam_path)




    # predict MANO
    # need hawor_slam_w_scale_
    # save hawor_mano_output
    pred_trans, pred_rot, pred_hand_pose, pred_betas, pred_valid = hawor_infiller(args, start_idx, end_idx, frame_chunks_all)


    # save pred MANO
    #--------------------------------
    # Define output path for HDF5 file
    hdf5_path = os.path.join(output_folder, f"hawor_mano_output.hdf5")

    with h5py.File(hdf5_path, 'w') as f:
        # Save tensor data
        f.create_dataset('pred_trans', data=pred_trans.cpu().numpy())
        f.create_dataset('pred_rot', data=pred_rot.cpu().numpy())
        f.create_dataset('pred_hand_pose', data=pred_hand_pose.cpu().numpy())
        f.create_dataset('pred_betas', data=pred_betas.cpu().numpy())
        f.create_dataset('pred_valid', data=pred_valid)
        
        # # Save left hand data
        # left_grp = f.create_group('left_hand')
        # left_grp.create_dataset('vertices', data=left_dict['vertices'].cpu().numpy())
        # left_grp.create_dataset('faces', data=left_dict['faces'])
        
        # # Save right hand data  
        # right_grp = f.create_group('right_hand')
        # right_grp.create_dataset('vertices', data=right_dict['vertices'].cpu().numpy())
        # right_grp.create_dataset('faces', data=right_dict['faces'])
        
        # Save camera parameters
        f.create_dataset('img_focal', data=img_focal)
        f.create_dataset('R_c2w_sla_all', data=R_c2w_sla_all)  # .cpu().numpy()
        f.create_dataset('t_c2w_sla_all', data=t_c2w_sla_all)  # .cpu().numpy()
        
        # Save metadata
        f.attrs['start_idx'] = start_idx
        f.attrs['end_idx'] = end_idx
        f.attrs['num_frames'] = pred_trans.shape[1]
        f.attrs['num_hands'] = pred_trans.shape[0]
    #--------------------------------








    print(pred_trans.shape)
    print(pred_rot.shape)
    print(pred_hand_pose.shape)
    print(pred_betas.shape)
    print(pred_valid.shape)
    # torch.Size([2, 121, 3])
    # torch.Size([2, 121, 3])
    # torch.Size([2, 121, 45])
    # torch.Size([2, 121, 10])
    # (2, 121)


    print(pred_trans[:,0,:])
    # tensor([[[ 5.2763e-02,  2.9875e-01,  3.7614e-01],
    #         [ 5.1937e-02,  2.7690e-01,  3.7960e-01],
    #         [ 5.4164e-02,  2.5269e-01,  3.7565e-01],
    #         [ 5.0309e-02,  2.4492e-01,  4.1966e-01],
    #         [ 5.1270e-02,  2.1371e-01,  4.0368e-01],
    #         [ 5.8140e-02,  1.9409e-01,  3.9068e-01],

    print(pred_rot[:,0,:])
    # tensor([[[ 1.4882, -1.4465,  0.7306],
    #      [ 1.5248, -1.5036,  0.7112],
    #      [ 1.5406, -1.5687,  0.6926],
    #      [ 1.5620, -1.6212,  0.6796],
    #      [ 1.5158, -1.6495,  0.6873],
    


    print(pred_hand_pose[:,0,:])
    # tensor([[[ 5.5183e-02,  1.3008e-01, -6.2637e-01,  ...,  3.4755e-01, -1.2161e-01, -4.5909e-01],
    #         [ 5.5079e-02,  1.3087e-01, -6.1709e-01,  ...,  3.5079e-01, -1.1819e-01, -4.5808e-01],
    #         [ 5.2198e-02,  1.3276e-01, -6.1086e-01,  ...,  3.6174e-01, -1.2640e-01, -4.5508e-01],
    #         ...,
    #         [-2.5895e-05,  5.0903e-02, -6.8017e-01,  ...,  3.1251e-01, -1.0565e-01, -4.5815e-01],
    #         [ 1.4962e-04,  5.1760e-02, -6.7750e-01,  ...,  3.1596e-01, -1.0706e-01, -4.6412e-01],
    #         [-9.9970e-04,  5.7923e-02, -6.7440e-01,  ...,  3.1551e-01, -9.2065e-02, -4.7502e-01]],

    #         [[ 1.1308e-01, -1.3639e-01,  1.5357e-01,  ...,  3.6875e-01,  1.2647e-01,  2.3557e-01],
    #         [ 1.1306e-01, -1.3056e-01,  1.3600e-01,  ...,  3.6226e-01,  1.7318e-01,  2.1566e-01],
    #         [ 1.0343e-01, -1.2020e-01,  1.3414e-01,  ...,  3.2052e-01,  2.3839e-01,  2.3204e-01],
    #         ...,
    #         [ 8.6537e-02, -2.2854e-01,  2.7028e-01,  ...,  6.9649e-01, -2.0701e-01,  5.3867e-01],
    #         [ 8.8187e-02, -2.3399e-01,  2.6639e-01,  ...,  6.9559e-01, -2.0305e-01,  5.3859e-01],
    #         [ 0.0000e+00,  0.0000e+00,  0.0000e+00,  ...,  0.0000e+00,  0.0000e+00,  0.0000e+00]]])
    print(pred_betas[:,0,:])
    # tensor([[[-1.3714,  0.6510, -1.9258,  ..., -0.1752,  0.2369,  1.4219],
    #         [-1.6196,  0.8697, -2.0691,  ..., -0.1634,  0.1950,  1.4755],
    #         [-1.6913,  0.8644, -2.1261,  ..., -0.1360,  0.1489,  1.5021],
    #         ...,
    #         [-1.4728, -0.1050, -2.4812,  ...,  0.5603,  0.5884,  1.1360],
    #         [-0.9531,  0.2448, -1.5821,  ...,  0.2592,  0.3299,  1.2647],
    #         [-0.9494,  0.0964, -1.9466,  ...,  0.3050,  0.4500,  1.1132]],

    #         [[-2.1545, -0.5087, -2.9966,  ...,  0.4970,  0.4255,  1.2927],
    #         [-2.1169, -0.7827, -2.9218,  ...,  0.7793,  0.6246,  0.9754],
    #         [-2.4953, -0.6682, -3.5566,  ...,  0.7170,  0.6373,  1.2097],
    #         ...,
    #         [-2.0549,  0.2924, -3.0447,  ...,  0.2177,  0.1715,  1.8134],
    #         [-2.1313,  0.3359, -2.9823,  ...,  0.1650,  0.1327,  1.8509],
    #         [ 0.0000,  0.0000,  0.0000,  ...,  0.0000,  0.0000,  0.0000]]])





    # from mano to verts. it will modify mano
    #--------------------------------
    # vis sequence for this video
    hand2idx = {
        "left": 0,
        "right": 1,
    }
    vis_start = 0
    vis_end = pred_trans.shape[1] - 1
            
    # get faces
    faces = get_mano_faces()
    faces_new = np.array([[92, 38, 234],
            [234, 38, 239],
            [38, 122, 239],
            [239, 122, 279],
            [122, 118, 279],
            [279, 118, 215],
            [118, 117, 215],
            [215, 117, 214],
            [117, 119, 214],
            [214, 119, 121],
            [119, 120, 121],
            [121, 120, 78],
            [120, 108, 78],
            [78, 108, 79]])
    faces_right = np.concatenate([faces, faces_new], axis=0)

    # get right hand vertices
    hand = 'right'
    hand_idx = hand2idx[hand]
    # get low level mesh (absolute wrt world) from low dim states (hand shape, pose, rot, trans) by running mano model
    pred_glob_r = run_mano(pred_trans[hand_idx:hand_idx+1, vis_start:vis_end], pred_rot[hand_idx:hand_idx+1, vis_start:vis_end], pred_hand_pose[hand_idx:hand_idx+1, vis_start:vis_end], betas=pred_betas[hand_idx:hand_idx+1, vis_start:vis_end])
    print(pred_glob_r.keys())  # dict_keys(['joints', 'vertices'])
    print(pred_glob_r['joints'].shape)
    print(pred_glob_r['vertices'].shape)
    # torch.Size([1, 120, 21, 3])
    # torch.Size([1, 120, 778, 3])
    right_verts = pred_glob_r['vertices'][0]
    right_dict = {
            'vertices': right_verts.unsqueeze(0),
            'faces': faces_right,
        }

    # get left hand vertices
    faces_left = faces_right[:,[0,2,1]]
    hand = 'left'
    hand_idx = hand2idx[hand]
    pred_glob_l = run_mano_left(pred_trans[hand_idx:hand_idx+1, vis_start:vis_end], pred_rot[hand_idx:hand_idx+1, vis_start:vis_end], pred_hand_pose[hand_idx:hand_idx+1, vis_start:vis_end], betas=pred_betas[hand_idx:hand_idx+1, vis_start:vis_end])
    left_verts = pred_glob_l['vertices'][0]
    left_dict = {
            'vertices': left_verts.unsqueeze(0),
            'faces': faces_left,
        }

    # R_x = torch.tensor([[1,  0,  0],
    #                     [0, -1,  0],
    #                     [0,  0, -1]]).float()
    # # flip cam
    # R_c2w_sla_all = torch.einsum('ij,njk->nik', R_x, R_c2w_sla_all) 
    # t_c2w_sla_all = torch.einsum('ij,nj->ni', R_x, t_c2w_sla_all)

    # # flip hand_world
    # R_w2c_sla_all = R_c2w_sla_all.transpose(-1, -2)
    # t_w2c_sla_all = -torch.einsum("bij,bj->bi", R_w2c_sla_all, t_c2w_sla_all)

    # # flip hand_cam
    # left_dict['vertices'] = torch.einsum('ij,btnj->btni', R_x, left_dict['vertices'].cpu())
    # right_dict['vertices'] = torch.einsum('ij,btnj->btni', R_x, right_dict['vertices'].cpu())
    #--------------------------------



    # save verts
    #--------------------------------
    # Define output path for HDF5 file
    hdf5_path = os.path.join(output_folder, f"hawor_vertices_output.hdf5")

    with h5py.File(hdf5_path, 'w') as f:

        # Save left hand data
        left_grp = f.create_group('left_hand')
        left_grp.create_dataset('vertices', data=left_dict['vertices'].cpu().numpy())
        left_grp.create_dataset('faces', data=left_dict['faces'])
        
        # Save right hand data  
        right_grp = f.create_group('right_hand')
        right_grp.create_dataset('vertices', data=right_dict['vertices'].cpu().numpy())
        right_grp.create_dataset('faces', data=right_dict['faces'])

        # Save camera parameters
        f.create_dataset('img_focal', data=img_focal)
        f.create_dataset('R_c2w_sla_all', data=R_c2w_sla_all)  # .cpu().numpy()
        f.create_dataset('t_c2w_sla_all', data=t_c2w_sla_all)  # .cpu().numpy()
        
    #--------------------------------





    # # Here we use aitviewer(https://github.com/eth-ait/aitviewer) for simple visualization.
    # if args.vis_mode == 'world': 
    #     output_pth = os.path.join(output_folder, f"vis_{vis_start}_{vis_end}")
    #     if not os.path.exists(output_pth):
    #         os.makedirs(output_pth)
    #     image_names = imgfiles[vis_start:vis_end]
    #     print(f"vis {vis_start} to {vis_end}")
    #     # output_pth: output video
    #     run_vis2_on_video(left_dict, right_dict, output_pth, img_focal, image_names, R_c2w=R_c2w_sla_all[vis_start:vis_end], t_c2w=t_c2w_sla_all[vis_start:vis_end])
    # elif args.vis_mode == 'cam':
    #     output_pth = os.path.join(output_folder, f"vis_{vis_start}_{vis_end}")
    #     if not os.path.exists(output_pth):
    #         os.makedirs(output_pth)
    #     image_names = imgfiles[vis_start:vis_end]
    #     print(f"vis {vis_start} to {vis_end}")
    #     run_vis2_on_video_cam(left_dict, right_dict, output_pth, img_focal, image_names, R_w2c=R_w2c_sla_all[vis_start:vis_end], t_w2c=t_w2c_sla_all[vis_start:vis_end])

    print("finish")



