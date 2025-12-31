# Python standard library imports
import argparse
import os
import select
import sys
import threading
import time
from datetime import datetime
import yaml

# Third-party library imports
import cv2
import h5py
import hydra
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from torchvision.transforms.functional import to_tensor

# Computer vision model imports
from cutie.inference.inference_core import InferenceCore
from cutie.utils.get_default_model import get_default_model
from segment_anything import sam_model_registry, SamPredictor

# Local imports
from diffusion_policy_3d.common.pytorch_util import dict_apply
# ImportError: cannot import name 'get_image_url' from 'inference_utils.utils'
# from inference_utils.utils import (cubic_spline_interpolation_7d, clear_input_buffer,
#                                     get_start_command, load_config, show_mask, update_array,
#                                     get_image_url, preprocess_img, check_url, timer, log)
import sys
sys.path.append('/data/Project/videopolicy/')
from inference_utils.utils import (cubic_spline_interpolation_7d, clear_input_buffer,
                                    get_start_command, load_config, show_mask, update_array,
                                    preprocess_img, check_url, timer, log)

# Register now resolver
def now_resolver(pattern: str):
    """Handle ${now:} time formatting"""
    return datetime.now().strftime(pattern)

# Register resolvers
OmegaConf.register_new_resolver("now", now_resolver, replace=True)
OmegaConf.register_new_resolver("eval", eval, replace=True)

from robot_libs.aoyi_hand_module_modbus import Hand
from robot_libs.realman_arm_module import ArmControl
from train import TrainDP3Workspace
from robot_libs.realsense_image_module import Image 
from dp3.diffusion_policy_3d.common import process_pc 
import open3d as o3d

from lib.utils.transformation_hand import *
from lib.utils.transformation import *

base2cam = np.loadtxt('/data/Project/videopolicy/robot_data/base2cam.txt')
cam2base = get_inverse_transformation(base2cam)
coord_transform_base2cam = cam2base
coord_transform_cam2base = base2cam


arm_recover_speed = 10


def visualize_pc(pc):
    xyz = pc[:, :3]  # (N, 3)
    # rgb = pc[:, 3:] / 255.0  # Normalize RGB to [0, 1] range

    PointCloud = o3d.geometry.PointCloud()
    PointCloud.points = o3d.utility.Vector3dVector(xyz)  # Set XYZ coordinates
    # PointCloud.colors = o3d.utility.Vector3dVector(rgb) 

    o3d.visualization.draw_geometries([PointCloud])


class RoboticsSystem:
    def __init__(self, args):
        self.args = args
        self.config = self.load_inference_config()
        self.running = True

        self.init_robot()
        print("init_robot done--------")
        self.init_robot_state()
        print("init_robot_state done--------")
        self.init_controller()
        print("init_controller done--------")
        # self.init_planner()
        # print("init_planner done--------")
        self.init_utils_and_data()
        print("init_utils_and_data done--------")
        self.init_threads()
        print("init_threads done--------")


    def load_inference_config(self):
        """Load system configuration from YAML file"""
        config_path = os.path.join('/data/Project/videopolicy/inference_utils/config.yaml')
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)


    def init_robot(self):
        # Initialize hands
        self.left_hand = Hand(port=self.config['robot']['hands']['left']['port'])

        # Initialize arms
        self.left_arm = ArmControl(ip=self.config['robot']['arms']['left']['ip'])

        # Initialize cameras
        # self.right_first_image_processor = Image(self.config['cameras']['right_first']['sn'])
        self.third_image_processor = Image(self.config['cameras']['third']['sn'])


    def init_robot_state(self):
        self.left_init_xyz_wxyz  = self.config['robot']['arms']['left']['init_xyz_wxyz']

        # Initialize hands
        self.set_left_hand_open()
        # ask if close hand
        # input("Press <Enter> to close hands")

        self.left_hand.set_angles(self.target_left_hand_joint)
        # self.right_hand_state = "open"

        input("Press <Enter> to move arms")

        # Initialize arms
        self.left_arm.robot.Clear_System_Err()
        # self.left_init_xyz_wxyz = np.clip(self.left_init_xyz_wxyz, self.dof_lower_limits, self.dof_upper_limits)
        self.left_arm.move_quaternion_CANFD(self.left_init_xyz_wxyz)  # 10

        self.left_arm.robot.Clear_System_Err()

        self.target_left_arm_joint  = np.array(self.left_init_xyz_wxyz)[None, :]
        self.update_target = True
        self.in_post_run = True


    def init_controller(self):
        self.device = torch.device('cuda:0')

        main_config_path = os.path.join(os.path.dirname(__file__), 'diffusion_policy_3d', 'config', 'dp3.yaml')
        task_config_path = os.path.join(os.path.dirname(__file__), 'diffusion_policy_3d', 'config', 'task', 'grasping.yaml')
        print(os.path.dirname(__file__))
        print(main_config_path)
        print(task_config_path)
        
        self.cfg = load_config(
            main_config_path=main_config_path,
            task_config_path=task_config_path
        )

        # print(self.cfg)
        # print(self.cfg.policy._target_)  # diffusion_policy_3d.policy.dp3.DP3
        workspace = TrainDP3Workspace(self.cfg)
        # workspace = hydra.utils.get_class(self.cfg._target_)(self.cfg)

        # start_ckpt_path = os.path.join(os.path.dirname(__file__), 'diffusion_policy_3d', 'checkpoints', 'latest.pth')
        # print(os.path.dirname(__file__), '-------------------')
        # start_ckpt_path = '/home/descfly/zhangjiayuan/Project/DexKnotVLA/baseline/3D-Diffusion-Policy/3D-Diffusion-Policy/data/outputs/knot-dp3-0807_seed1/checkpoints/latest.ckpt'
        
        start_ckpt_path = '/data/Project/videopolicy/dp3/outputs/grasping-dp3-251230_seed0/checkpoints/epoch=3000-train_action_mse_error=0.000.ckpt'
        
        workspace.load_checkpoint(path=start_ckpt_path)
        print(f"Loaded checkpoint from {start_ckpt_path}")

        self.policy = workspace.model
        self.policy.eval().to(self.device)

        # Initialize SAM
        sam_checkpoint = self.config['sam']['checkpoint']
        model_type = self.config['sam']['model_type']
        self.sam = sam_model_registry[model_type](checkpoint=sam_checkpoint)
        self.sam.to(device=self.device)
        self.predictor = SamPredictor(self.sam)
        
        # Initialize Cutie
        self.cutie = get_default_model()
        self.processor = InferenceCore(self.cutie, cfg=self.cutie.cfg)
        self.processor.max_internal_size = -1


    # def init_planner(self):
    #     if not self.args.manual:
    #         assert check_url(self.config["planner"]["base_url"]), "URL is not working!"
    #         print("URL checked")
    #         self.planner = DexGraspVLAPlanner(
    #             api_key=self.config["planner"]["api_key"], 
    #             base_url=self.config["planner"]["base_url"])


    def init_utils_and_data(self):
        self.record_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'logs', self.config['logging']['exp_name'])
        os.makedirs(self.record_dir, exist_ok=True)
        # resolution = self.config['cameras']['third']['n_pc']
        self.n_pc = self.config['cameras']['third']['n_pc']

        # self.right_first_color_image_buffer = np.zeros((self.cfg.n_obs_steps, resolution[1], resolution[0], 3))
        
        # self.top_camera_buffer       = np.zeros((self.cfg.n_obs_steps, resolution[1], resolution[0], 4))
        # self.top_camera_depth_buffer       = np.zeros((self.cfg.n_obs_steps, resolution[1], resolution[0]))
        self.third_pc_buffer                = np.zeros((self.cfg.n_obs_steps, self.n_pc, 3))
        # print('self.third_pc_buffer.shape')
        # print(self.third_pc_buffer.shape)
        self.state_buffer                   = np.zeros((self.cfg.n_obs_steps, 13))
 
        # self.right_cam_buffer              = []
        # self.rgbm_buffer                   = []
        # self.top_camera_depth_buffer_save = []  # New list for depth images
        # self.state_buffer_save             = []
        # self.action_buffer                 = []

        self.height_threshold = 0


    def init_threads(self):
        # Start a background thread to handle keyboard input
        self.arm_control_thread = threading.Thread(target=self.low_level_control, daemon=True)
        self.arm_control_thread.start()

        self.hand_control_thread = threading.Thread(target=self.low_level_hand_control, daemon=True)
        self.hand_control_thread.start()

        self.camera_thread = threading.Thread(target=self.capture_images, daemon=True)
        self.camera_thread.start()

        self.keyboard_listener_thread = threading.Thread(target=self.keyboard_listener, daemon=True)
        self.keyboard_listener_thread.start()

        # if not self.args.manual:
        #     self.check_grasp_success_thread = threading.Thread(target=self.check_grasp_success, daemon=True)
        #     self.check_grasp_success_thread.start()

        self.monitor_execution_time_thread = threading.Thread(target=self.monitor_execution_time, daemon=True)
        self.monitor_execution_time_thread.start()


    def low_level_control(self):
        self.init_low_level_control = True
        while True:
            if self.update_target:
                if self.init_low_level_control:
                    left_arm_joint = self.left_arm.get_current_quaternion()
                    self.init_low_level_control = False
                else:
                    left_arm_joint = self.left_arm_traj_interp[self.low_level_target_joint_index]

                left_points_7d = np.array([
                    left_arm_joint,
                    self.target_left_arm_joint[0],
                ])

                interpolation_num = self.config['control']['arm_trajectory']['interpolation_num']

                self.left_arm_traj_interp = cubic_spline_interpolation_7d(left_points_7d, step=(1 / interpolation_num))
                self.low_level_target_joint_index = 0
                self.update_target = False

            if not self.in_post_run:
                self.left_arm.move_quaternion_CANFD(self.left_arm_traj_interp[self.low_level_target_joint_index])
            self.low_level_target_joint_index += 1
            time.sleep(0.01)

            if self.low_level_target_joint_index >= interpolation_num - 1:
                self.low_level_target_joint_index = interpolation_num - 1

            if not self.running:
                break


    def low_level_hand_control(self):
        while True:
            self.left_hand.set_angles(self.target_left_hand_joint)
            self.left_hand_joint = self.left_hand.get_angles()
            time.sleep(0.05)  # TODO: The delay here may need adjustment
            if not self.running:
                break


    def capture_images(self):
        while True:

            color_image, depth_image = self.third_image_processor.capture_frame()
            color_image = cv2.cvtColor(color_image, cv2.COLOR_BGR2RGB)
            self.top_camera = color_image
            self.top_camera_depth = depth_image

            # # show the image
            # cv2.imshow('top_camera', cv2.cvtColor(color_image, cv2.COLOR_BGR2RGB) )
            # cv2.imshow('top_camera_depth', self.top_camera_depth)
            # cv2.waitKey(1)

            # print('self.top_camera.shape')
            # print(self.top_camera.shape)
            # print(self.top_camera_depth.shape)
            # (480, 640, 3)
            # (480, 640)
            if not self.running:
                break


    def keyboard_listener(self):
        """Thread to listen for keyboard input"""
        while True:
            if not self.in_post_run:
                if select.select([sys.stdin], [], [], 0.1)[0]:
                    sys.stdin.readline()
                    self.log("<Enter> detected, ending this episode.")

                    timestamp = time.strftime("%Y%m%d_%H%M%S")

                    head_img_path = os.path.join(self.img_dir, f"{timestamp}_head_image_finish.png")
                    cv2.imwrite(head_img_path, cv2.cvtColor(self.top_camera, cv2.COLOR_BGR2RGB))
                    self.log(f"Head camera image saved.")

                    self.in_post_run = True
            else:
                time.sleep(0.1)  # Avoid excessive CPU usage
            if not self.running:
                break


    # def check_grasp_success(self):
    #     while True:
    #         if not self.in_post_run:
    #             current_pose = self.right_arm.get_current_pose()
    #             current_height = current_pose[2]
    #             if current_height > self.height_threshold and self.right_hand_state == "close":
    #                 # base64_image = encode_image_to_base64(self.top_camera[..., ::-1])
    #                 base64_image = encode_image_to_base64(self.top_camera)
    #                 image_url = f"data:image/png;base64,{base64_image}"
    #                 with timer("check_grasp_success", self.log_file):
    #                     if self.planner.request_task(
    #                         frame_path=image_url,
    #                         task_name="check_grasp_success",
    #                     ):
    #                         self.in_post_run = True
    #                         self.log("Planner believes the task is done.")
    #         time.sleep(0.1)
    #         if not self.running:
    #             break


    def monitor_execution_time(self):
        """Thread to monitor task execution time"""
        max_duration = self.config['control']['monitor']['max_episode_duration']
        
        while True:
            if not self.in_post_run:
                elapsed_time = time.time() - self.episode_start
                if elapsed_time > max_duration:
                    print(f"Episode exceeded maximum duration of {max_duration}s")
                    self.in_post_run = True
            # Reduce CPU usage
            time.sleep(1)
            if not self.running:
                break


    def run(self):
        if self.args.manual:
            self.run_manual()
        else:
            self.run_planner()




    def run_manual(self):
        print('run_manual----')
        while True:

            # self.args = args
            # self.config = self.load_inference_config()
            # self.running = True

            # self.init_robot()
            # print("init_robot done--------")
            # self.init_robot_state()
            # print("init_robot_state done--------")
            # self.init_controller()
            # print("init_controller done--------")
            # self.init_planner()
            # print("init_planner done--------")
            self.init_utils_and_data()
            print("init_utils_and_data done--------")
            # self.init_threads()
            # print("init_threads done--------")

            if not get_start_command():
                print("Bye.")
                break
            # Setup
            self.time_step = 0
            self.init_episode(manual=True)


            # Receive bounging box and track mask
            bbox = self.mark_bbox_manual()
            self.initialize_sam_cutie(bbox)
            self.reset_flags()
            self.log("Controller starts executing the current instruction.")
            time.sleep(3)
            # action1
            # nsteps_of_action1 = 1200
            # time_step_of_action1 = 0

            # Execute grasping
            while True:
                # print(self.time_step)
                if self.in_post_run:
                    break
                state = self.get_state_hawor_mano()
                mask = self.get_mask()

                # convert to torch tensor
                top_camera = torch.from_numpy(self.top_camera).unsqueeze(0)
                top_camera_depth = torch.from_numpy(self.top_camera_depth).unsqueeze(0)[...,None]
                mask = torch.from_numpy(mask).unsqueeze(0)[...,None]

                pc = self.get_pc(top_camera, top_camera_depth, mask, self.n_pc)
                self.pc = pc.copy()

                def visualize_pc_with_coord(pc):
                    xyz = pc[:, :3]  # (N, 3)
                    # rgb = pc[:, 3:] / 255.0  # Normalize RGB to [0, 1] range

                    PointCloud = o3d.geometry.PointCloud()
                    PointCloud.points = o3d.utility.Vector3dVector(xyz)  # Set XYZ coordinates
                    # PointCloud.colors = o3d.utility.Vector3dVector(rgb) 

                    # Add coordinate frame with axes of 0.1m length
                    coord_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.5, origin=[0, 0, 0])

                    o3d.visualization.draw_geometries([PointCloud, coord_frame])
                                    


                def visualize_pc_with_coord_and_ball(pc):
                    xyz = pc[:, :3]  # (N, 3)
                    # rgb = pc[:, 3:] / 255.0  # Normalize RGB to [0, 1] range
                    
                    PointCloud = o3d.geometry.PointCloud()
                    PointCloud.points = o3d.utility.Vector3dVector(xyz)  # Set XYZ coordinates
                    # PointCloud.colors = o3d.utility.Vector3dVector(rgb)
                    
                    # Add coordinate frame with axes of 0.1m length
                    coord_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.1, origin=[0, 0, 0])
                    
                    # Create a semi-transparent sphere with radius 0.3
                    sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.3)
                    sphere.paint_uniform_color([1, 0, 0])  # Blue color
                    sphere.compute_vertex_normals()
                    
                    # Create material for semi-transparency
                    sphere_material = o3d.visualization.rendering.MaterialRecord()
                    sphere_material.shader = 'defaultLitTransparency'
                    sphere_material.base_color = [0.1, 0.1, 0.7, 0.3]  # RGBA with alpha = 0.3 (semi-transparent)
                    
                    # Visualize all geometries
                    o3d.visualization.draw_geometries(
                        [PointCloud, coord_frame, sphere], 
                        mesh_show_wireframe=True,
                        mesh_show_back_face=True
                    )


                # print('actual state', state)
                # visualize_pc_with_coord(pc[0])

                # # read data as state
                # #-------------------
                # file_path = '/data/Project/videopolicy/rgbd_data/data_dp3/test/1.hdf5'

                # # Open the HDF5 file in read mode
                # with h5py.File(file_path, 'r') as f:
                #     state_data = f['state'][:][0]  # Load into memory as a numpy array
                #     pc_data = f['top_camera_pc'][:]
                # print('data state', state_data)
                # # visualize_pc_with_coord(pc_data[0])
                # state = state_data
                # pc = pc_data[0]

                # #-------------------


                obs = self.get_obs(state, pc)  # TODO: There might be misalignment between mask and image, needs verification
                attn_map_output_path = os.path.join(self.current_attn_maps_dir, f'{self.time_step}.pkl') if self.args.gen_attn_map else None
                self.time_step += 1

                # time_step_of_action1 += 1
                # if time_step_of_action1 == nsteps_of_action1:
                #     break
                
                # print('obs---')
                # print(obs)
                obs_dict_np = self.process_obs(env_obs=obs, shape_meta=self.cfg.task.shape_meta)
                obs_dict = dict_apply(obs_dict_np, 
                    lambda x: torch.from_numpy(x).unsqueeze(0).to(self.device))
                # print('obs_dict')
                # print(obs_dict['point_cloud'].shape)
                with torch.no_grad():
                    action_pred = self.policy.predict_action(obs_dict)
                    action = action_pred['action_pred'].detach().to('cpu').numpy()
                    action = action[0]  # squeeze the first dim
                # save h5 for debugging
                # # Create new HDF5 file and copy original contents
                # output_path_temp = './inference.hdf5'
                # with h5py.File(output_path_temp, 'w') as out_f:
                #     # Save state and action
                #     out_f.create_dataset('action', data=action)
                    
                
                self.execute_action(action)

                # input_key = input('Press Enter to continue, press q to break...')
                # if input_key == 'q':
                #     break

            # self.in_post_run = True
            # self.update_target = False
            # robot_angles_path = '/home/zhangjiayuan/Project/DexKnotVLA/DexKnotVLA/data_replay/knot/hdf5/bag4/20.txt'
            # self.replay(robot_angles_path)

            # Finish and reset
            self.close_episode()
            # setting post run here is so important; otherwise the robot will not reset
            # self.in_post_run = True

            self.init_robot_state()

            # self.right_finish_reset()

 

    def init_episode(self, manual=False):
        # Create episode directory
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        self.current_episode_dir = os.path.join(self.record_dir, timestamp)
        os.makedirs(self.current_episode_dir, exist_ok=True)

        # Create log file
        self.log_file_path = os.path.join(self.current_episode_dir, 'log.txt')
        self.log_file = open(self.log_file_path, 'w')

        if manual:
            self.log(f"Episode starts, using manual mode.")
        else:
            self.log(f"Episode starts, using planner mode.")

        # Create image directory
        self.img_dir = os.path.join(self.current_episode_dir, 'images')
        os.makedirs(self.img_dir, exist_ok=True)

        if not manual:
            self.planner.set_logging(self.log_file, self.img_dir)

        # Initialize data buffers and video writer
        if self.args.save_deployment_data:
            self.top_camera_buffer_save          = []
            self.top_camera_depth_buffer_save    = []
            self.mask_buffer_save                = []
            self.top_camera_pc_buffer_save       = []
            self.state_buffer_save               = []
            self.action_buffer_save              = []



        # Create attention maps directory
        if self.args.gen_attn_map:
            self.current_attn_maps_dir = os.path.join(self.current_episode_dir, 'attn_maps')
            os.makedirs(self.current_attn_maps_dir, exist_ok=True)

    # this will show_and_save_image_with_bbox
    def mark_bbox_manual(self):
        # Save original image
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        img_filename = f"{timestamp}_head_image_start.png"
        img_path = os.path.join(self.img_dir, img_filename)
        cv2.imwrite(img_path, cv2.cvtColor(self.top_camera, cv2.COLOR_BGR2RGB))
        # Display image and get bounding box
        plt.figure()
        # plt.imshow( self.top_camera[..., ::-1], cv2.COLOR_BGR2RGB )  
        # plt.imshow( self.top_camera[..., ::-1] )  
        plt.imshow( self.top_camera )  
        plt.axis('off')
        plt.title("Please click two points to define the bounding box (top left and bottom right)")
        bbox_points = plt.ginput(n=2, timeout=0)
        plt.close()
        (x1, y1), (x2, y2) = bbox_points
        bbox = np.array([min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)])

        # Save image with bounding box
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        img_with_bbox_filename = f"{timestamp}_head_image_with_bbox.png"
        # self.show_and_save_image_with_bbox(self.top_camera[..., ::-1], bbox, img_with_bbox_filename)
        self.show_and_save_image_with_bbox(self.top_camera, bbox, img_with_bbox_filename)
        return bbox
    

    def initialize_sam_cutie(self, bbox):
        self.processor.clear_memory()
        torch.cuda.empty_cache()
        # self.predictor.set_image(self.top_camera[..., ::-1])
        self.predictor.set_image(self.top_camera)

        masks, scores, _ = self.predictor.predict(box=bbox, multimask_output=True)
        self.best_mask = masks[np.argmax(scores)]
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        img_with_mask_filename = f"{timestamp}_head_image_with_mask.png"
        # self.show_and_save_image_with_mask(self.top_camera[..., ::-1], self.best_mask, img_with_mask_filename)
        self.show_and_save_image_with_mask(self.top_camera, self.best_mask, img_with_mask_filename)

        # Reinitialize Cutie
        self.mask = torch.from_numpy(self.best_mask.astype('uint8')).cuda()
        self.objects = np.unique(self.best_mask.astype('uint8'))
        self.objects = self.objects[self.objects != 0].tolist()
        self.cutie_initialized = False  # Reset Cutie initialization flag


    # def process_user_prompt(self):
    #     # Show head camera image
    #     # plt.imshow(  self.top_camera[..., ::-1], cv2.COLOR_BGR2RGB )  
    #     plt.imshow(  self.top_camera )  
    #     plt.axis('off')
    #     plt.pause(1)

    #     # Save head camera image
    #     timestamp = time.strftime("%Y%m%d_%H%M%S")
    #     img_filename = f"{timestamp}_head_image_for_user_prompt.png"
    #     img_path = os.path.join(self.img_dir, img_filename)
    #     cv2.imwrite(img_path, self.top_camera)

    #     sys.stdin.flush()
    #     self.user_prompt = input("""Please enter your instruction: (It can be an abstract instruction like 'clear the table' or a specific object to be grabbed, such as 'grasp the red cups and blue cookies')\n>>>  """)
    #     self.log(f"User prompt: {self.user_prompt}")

    #     plt.close()

    #     with timer("classify user prompt", self.log_file):
    #         self.user_prompt_type = self.planner.request_task(
    #                         task_name="classify_user_prompt",
    #                         instruction=self.user_prompt,
    #                         max_token=256
    #         )
    #     self.log(f"User prompt type: {self.user_prompt_type}.")
    #     if self.user_prompt_type == "TypeI":  # Explicitly specifies grabbing specific items
    #         image_url = self.prepare_head_image()
    #         with timer("decompose user prompt", self.log_file):
    #             self.object_list = self.planner.request_task(
    #                         frame_path=image_url,
    #                         task_name="decompose_user_prompt",
    #                         instruction=self.user_prompt,
    #                         max_token=512
    #                     )
    #             self.log(f"Object list: {self.object_list}.")
    #     elif self.user_prompt_type == "TypeII":  # Abstract instruction without specific details
    #         pass
    #     else:
    #         raise ValueError(f"The user prompt type {self.user_prompt_type} is invalid.")


    # def get_current_instruction(self):
    #     if self.user_prompt_type == "TypeI":  # Explicitly specifies grabbing specific items
    #         self.current_instruction = self.object_list[0]
    #     elif self.user_prompt_type == "TypeII":  # Abstract instruction without specific details
    #         image_url = self.prepare_head_image()
    #         with timer("generate instruction", self.log_file):
    #             self.current_instruction = self.planner.request_task(
    #                         frame_path=image_url,
    #                         task_name="generate_instruction",
    #                         instruction=None,
    #                         max_token=512
    #                     )
    #     self.log(f"Current instruction: {self.current_instruction}")


    def mark_bbox_planner(self):
        image_url = self.prepare_head_image()
        with timer("mark bounding box", self.log_file):
            bbox_info = self.planner.request_task(
                    frame_path=image_url,
                    task_name="mark_bounding_box",
                    instruction=self.current_instruction
                )
        bbox = bbox_info['bbox_2d']
        self.log(f"Bounding box marked by the planner: {bbox}.")
        bbox = np.array(bbox)
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        img_with_bbox_filename = f"{timestamp}_head_image_with_bbox.png"
        # self.show_and_save_image_with_bbox(self.top_camera[..., ::-1], bbox, img_with_bbox_filename)
        self.show_and_save_image_with_bbox(self.top_camera, bbox, img_with_bbox_filename)
        return bbox


    # def check_complete(self):
    #     image_url = self.prepare_head_image()
    #     with timer("check instruction complete", self.log_file):
    #         self.current_instruction_complete = self.planner.request_task(
    #                         frame_path=image_url,
    #                         task_name="check_instruction_complete",
    #                         instruction=self.current_instruction
    #                     )
    #     if self.current_instruction_complete:
    #         self.log(f"Current instruction <{self.current_instruction}> is completed.")
    #         if self.user_prompt_type == "TypeI":
    #             self.object_list = self.object_list[1:]
    #             user_prompt_complete = len(self.object_list) == 0
    #         else:
    #             with timer("check user prompt complete", self.log_file):
    #                 user_prompt_complete = self.planner.request_task(
    #                                 frame_path=image_url,
    #                                 task_name="check_user_prompt_complete",
    #                                 instruction=None
    #                             )
    #     else:
    #         self.log(f"Current instruction <{self.current_instruction}> is not completed.")
    #         user_prompt_complete = False
    #     if user_prompt_complete:
    #         self.log(f"User prompt <{self.user_prompt}> is completed.")
    #     else:
    #         self.log(f"User prompt <{self.user_prompt}> is not completed.")
    #     return user_prompt_complete


    def show_and_save_image_with_bbox(self, image, bbox, filename):
        """Save and display image with bounding box
        
        Args:
            image: Original image
            bbox: Bounding box coordinates [x1, y1, x2, y2]
            filename: Filename to save
        """
        # Create an image with the same size as the original
        height, width = image.shape[:2]
        fig = plt.figure(figsize=(width/100, height/100), dpi=100)
        ax = plt.Axes(fig, [0., 0., 1., 1.])  # Create axes without margins
        ax.set_axis_off()
        fig.add_axes(ax)
        
        # Display image
        ax.imshow(image)
        
        # Get bounding box color and line width from config
        bbox_color = self.config['visualization']['bbox']['color']
        bbox_linewidth = self.config['visualization']['bbox']['linewidth']
        
        # Draw bounding box
        x1, y1, x2, y2 = bbox.astype(int)
        rect = plt.Rectangle((x1, y1), x2-x1, y2-y1, 
                            linewidth=bbox_linewidth, 
                            edgecolor=bbox_color, 
                            facecolor='none')
        ax.add_patch(rect)
        
        # Save image
        img_path = os.path.join(self.img_dir, filename)
        plt.savefig(img_path, bbox_inches='tight', pad_inches=0)
        
        # Display image
        plt.draw()
        plt.pause(0.5)
        plt.close(fig)
        
        self.log(f"Head camera image with bounding box saved.")


    def show_and_save_image_with_mask(self, image, mask, filename):
        """Save and display image with mask
        
        Args:
            image: Original image
            mask: Binary mask
            filename: Filename to save
        """
        # Create an image with the same size as the original
        height, width = image.shape[:2]
        fig = plt.figure(figsize=(width/100, height/100), dpi=100)
        ax = plt.Axes(fig, [0., 0., 1., 1.])  # Create axes without margins
        ax.set_axis_off()
        fig.add_axes(ax)
        
        # Display image
        ax.imshow( image )
        
        # Get mask color and random color settings from config
        mask_color = self.config['visualization']['mask']['color']
        
        # Display mask with configured color
        show_mask(mask, ax, color=mask_color)
        
        # Save image
        img_path = os.path.join(self.img_dir, filename)
        plt.savefig(img_path, bbox_inches='tight', pad_inches=0)
        
        # Display image
        plt.draw()
        plt.pause(0.5)
        plt.close(fig)
        
        self.log(f"Head camera image with mask saved.")


    def get_state_hawor_mano(self):
        '''
        hand
            convert dex to mano
        arm
            convert realman to hawor
        '''
        left_hand = self.left_hand_joint.copy()
        # left_arm_joint = self.unscale(self.left_arm.get_current_quaternion(),
        #                                                 self.dof_lower_limits[:7], 
        #                                                 self.dof_upper_limits[:7])
        # print('left_hand_dex----', left_hand_dex)

        left_arm_quaternion = self.left_arm.get_current_quaternion()
        left_arm_quaternion = transform_realman2hawor(left_arm_quaternion.copy(), coord_transform_base2cam)

        state = np.concatenate([left_arm_quaternion, left_hand])
        return state


    def get_mask(self):
        # Update Cutie mask
        with torch.no_grad():
            # image_tensor = to_tensor(self.top_camera[..., ::-1].copy()).cuda().float()
            image_tensor = to_tensor(self.top_camera.copy()).cuda().float()
            if self.cutie_initialized == False:
                output_prob = self.processor.step(image_tensor, self.mask, objects=self.objects)
                self.cutie_initialized = True
            else:
                output_prob = self.processor.step(image_tensor)
            current_mask = self.processor.output_prob_to_mask(output_prob)
            current_mask_np = current_mask.cpu().numpy().astype(np.uint8)
        return current_mask_np




    @staticmethod
    def get_pc(rgbd_data, d_data, m_data, n_pc):
        # print('rgbd_data.shape')
        # print(rgbd_data.shape)
        # print('d_data.shape')
        # print(d_data.shape)
        # print('m_data.shape')
        # print(m_data.shape)

        B, H, W, _ = rgbd_data.shape
        device = rgbd_data.device

        import open3d as o3d
        

        # Read the file content
        with open('/data/Project/videopolicy/robot_data/cam_K.txt', 'r') as file:
            content = file.read().strip()

        # Split the content into float values
        values = list(map(float, content.split()))

        # Reshape into a 3x3 camera intrinsic matrix
        cam_intrinsics = np.array(values).reshape(3, 3)

        # Extract fx, fy, cx, cy
        fx = cam_intrinsics[0, 0]
        fy = cam_intrinsics[1, 1]
        cx = cam_intrinsics[0, 2]
        cy = cam_intrinsics[1, 2]

        # # Print the values
        # print(f"fx: {fx}")
        # print(f"fy: {fy}")
        # print(f"cx: {cx}")
        # print(f"cy: {cy}")


        d_data = d_data /1000

        # generate pc
        #--------------------------------
        # Generate pixel coordinates grid
        u = torch.arange(W, device=device)
        v = torch.arange(H, device=device)
        u_grid, v_grid = torch.meshgrid(u, v, indexing='xy')
        uv_grid = torch.stack([u_grid, v_grid], dim=-1).float()  # (H, W, 2)
        uv_grid = uv_grid.unsqueeze(0).expand(B, -1, -1, -1)  # (B, H, W, 2)
        # print(uv_grid.shape)
        # torch.Size([24, 480, 640, 2])
        u_coords = uv_grid[..., 0]  # torch.Size([24, 480, 640])
        v_coords = uv_grid[..., 1]  # torch.Size([24, 480, 640])

        X = (u_coords - cx) * d_data[..., 0] / fx
        Y = (v_coords - cy) * d_data[..., 0] / fy
        Z = d_data[..., 0]
        xyz = torch.stack([X, Y, Z], dim=-1)  # (B, H, W, 3)
        # pc = torch.cat([xyz, rgbd_data], dim=-1)  # (B, H, W, 6)
        pc = xyz
            
        # Reshape to (B, H*W, 6) for flattened points
        pc = pc.view(B, H*W, pc.shape[-1])
        # print(pc.shape)
        # torch.Size([24, 307200, 3])
        # [B, H*W, 3]
        #--------------------------------

        n_sample        = n_pc
        n_sample_coarse = int(n_sample * 1.5)  

        # m_data are of image shape rather than pc
        m_data_with_depth= process_pc.compute_depth_mask(m_data, Z)
        valid_pc_list    = process_pc.filter_valid_points(pc, m_data_with_depth, B, device)
        valid_pc_list    = process_pc.remove_zero_points(valid_pc_list, device)
        coarse_pc        = process_pc.downsample(valid_pc_list, n_sample_coarse, device)
        filtered_pc_list = process_pc.remove_outliers(coarse_pc)
        pc_tar           = process_pc.downsample(filtered_pc_list, n_sample, device)

        #--------------------------------

        # vis_i_batch = 0
        # visualize_pc(pc_tar[vis_i_batch].cpu().numpy())

        # print(pc_tar.shape)
        # torch.Size([24, 4096, 3])
        # torch.Size([6, 4096, 3])
        # print('pc_tar----')
        # print(pc_tar.shape)
        # print(pc_tar)
        #--------------------------------



        # save pc and keypoints
        #--------------------------------
        # i_batch = 0
        # pc_points             = pc_tar.cpu().numpy().astype(np.float32)[i_batch]

        # import re
        # def get_next_output_path():
        #     base_dir = '/home/zhangjiayuan/Project/DexKnotVLA/DexKnotVLA/data_train_and_inf/pc/'
        #     os.makedirs(base_dir, exist_ok=True)
        #     # Find all existing numbered files
        #     existing_files = [f for f in os.listdir(base_dir) 
        #                     if re.match(r'^p_\d{4}\.npz$', f)]
        #     # Extract numbers and find maximum
        #     max_num = -1
        #     for f in existing_files:
        #         num = int(re.search(r'_(\d{4})\.npz', f).group(1))
        #         max_num = max(max_num, num)
        #     # Generate next number with leading zeros
        #     next_num = max_num + 1
        #     formatted_num = f"{next_num:04d}"
        #     return os.path.join(base_dir, f'p_{formatted_num}.npz')

        # # Usage example:
        # # output_path = get_next_output_path()
        # output_path = '/home/zhangjiayuan/Project/DexKnotVLA/DexKnotVLA/data_train_and_inf/pc/p_0000.npz'
        # np.savez(output_path,
        #         pc_points=pc_points,  # Convert to numpy first
        #         # pc_keypoints_id=pc_keypoints_id,  # Convert indices to numpy array
        #         # keypoints_visible_mask=keypoints_visible_mask
        #         )
        #--------------------------------
        pc_tar = pc_tar.cpu().numpy()
        return pc_tar



    def get_obs(self, state, third_pc):
        # Update image buffer
        # self.top_camera_with_mask = np.concatenate([
        #     self.top_camera,
        #     mask[..., None]
        # ], axis=-1)
        
        # self.right_first_color_image_buffer = update_array(
        #     self.right_first_color_image_buffer, 
        #     self.right_first_color_image.copy()
        # )
        # self.top_camera_buffer = update_array(
        #     self.top_camera_buffer, 
        #     self.top_camera_with_mask
        # )

        # self.top_camera_depth_buffer = update_array(
        #     self.top_camera_depth_buffer, 
        #     self.top_camera_depth.copy()
        # )
        # print('third_pc.shape')
        # print(third_pc.shape)
        # print('self.third_pc_buffer.shape')
        # print(self.third_pc_buffer.shape)
        self.third_pc_buffer = update_array(
            self.third_pc_buffer.copy(), 
            third_pc
        )
        self.state_buffer = update_array(
            self.state_buffer.copy(), 
            state
        )
        obs = {
                # "right_cam_img": self.right_first_color_image_buffer, 
                # "top_cam_depth": self.top_camera_depth_buffer, 
                "point_cloud": self.third_pc_buffer.copy(),  # top_cam_pc
                # "rgbm": self.top_camera_buffer, 
                "state": self.state_buffer.copy()
               }
        # these are fresh obs. must be consistent with shape meta
        # print('obs')
        # print(obs)
        return obs.copy()
    

    def process_obs(self, env_obs, shape_meta):
        """Get observation dictionary, using torch for image processing"""
        obs_dict_np = {}
        obs_shape_meta = shape_meta['obs']
        
        # print('env_obs----')
        # print(env_obs)
        for key, attr in obs_shape_meta.items():
            type = attr.get('type', 'low_dim')
            shape = attr.get('shape')
            # print('key----')
            # print(key)
            # print('attr----')
            # print(attr)
            # print('type----')
            # print(type)
            # print('shape')
            # print(shape)

            # if type == 'rgb':
            #     imgs_in = env_obs[key]
            #     rgb = torch.from_numpy(imgs_in[..., :3]).float()  # [T, H, W, 3]
            #     rgb = rgb.permute(0, 3, 1, 2)  # [T, 3, H, W]
            #     # Scale image
            #     rgb = F.interpolate(
            #         rgb / 255.0,
            #         size=(shape[1], shape[2]),
            #         mode='bilinear',
            #         align_corners=False
            #     )
            #     obs_dict_np[key] = rgb.numpy()


            # elif type == 'depth':
            #     imgs_in = env_obs[key]
            #     depth = torch.from_numpy( imgs_in[..., :] ).float().unsqueeze(-1)  # [T, H, W]
            #     depth = depth.permute(0, 3, 1, 2)  # [T, H, W]
            #     # Scale image
            #     # print(depth.shape)
            #     # torch.Size([1, 480, 640])
            #     # print(shape[0], shape[1])
            #     # 480 640
            #     depth = F.interpolate(
            #         depth,
            #         size=(shape[0], shape[1]),
            #         mode='bilinear',
            #         align_corners=False
            #     )
            #     obs_dict_np[key] = depth.numpy()

            # elif type == 'rgbm':  # Process mask image
            #     imgs_in = env_obs[key]
            #     # Convert to torch tensor and adjust dimensions
            #     rgb = torch.from_numpy(imgs_in[..., :3]).float()  # [T, H, W, 3]
            #     mask = torch.from_numpy(imgs_in[..., 3:]).float()
            #     # Adjust channel order
            #     rgb = rgb.permute(0, 3, 1, 2)  # [T, 3, H, W]
            #     # Scale RGB
            #     rgb = F.interpolate(
            #         rgb / 255.0,
            #         size=(shape[1], shape[2]),  # Use the size specified in shape_meta
            #         mode='bilinear',
            #         align_corners=False
            #     )
            #     # Process mask
            #     mask = mask.permute(0, 3, 1, 2)  # [T, 1, H, W]
            #     mask = F.interpolate(
            #         mask,
            #         size=(shape[1], shape[2]),
            #         mode='nearest'
            #     )
            #     mask = (mask > 0.5).float()
            #     # Combine RGB and mask
            #     out_imgs = torch.cat([rgb, mask], dim=1)  # [T, 4, H, W]
            #     obs_dict_np[key] = out_imgs.numpy()

            if type == 'point_cloud':
                obs_dict_np[key] = env_obs[key].astype(np.float32)

            elif type == 'low_dim':
                obs_dict_np[key] = env_obs[key].astype(np.float32)
        
        return obs_dict_np


    def execute_action(self, action):
        '''
        input: 
            wrist: hawor frame xyz_wxyz
            hand: mano
        convert to:
            wrist: realman frame
            hand: dex 
        '''
        print('execute_action----')

        # action_dex = np.zeros((action.shape[0], 13))
        # for i in range(len(action_dex)):
        #     action_dex[i,:7] = transform_hawor2realman(action[i,:7].copy(), coord_transform_cam2base)
        # action_dex[:, 7:] = mano2dex(action[:, 7:].copy())
        for i in range(len(action)):
            action[i,:7] = transform_hawor2realman(action[i,:7].copy(), coord_transform_cam2base)
   
        chunk_s = 0
        chunk_e = 64
        for k in range(chunk_s, chunk_e):
            print('k=', k)


            # Execute action by assigning class variable 
            #---------------
            # self.target_left_arm_joint = self.scale(action[k:k+1, 0:7], self.dof_lower_limits[:7], self.dof_upper_limits[:7])

            # change arm xyz_wxyz in base frame
            # action_dex[:, 0] -= 0.2 
            # action_dex[:, 1] += 0.1 
            # action_dex[:, 2] -= 0.2
            self.target_left_arm_joint = action[k+chunk_s:k+chunk_s+1, 0:7]
            self.update_target = True

            future_left_hand_joints = np.clip(action[k+chunk_s:k+chunk_e, 7:13], 0, 1)[0]
            # set the hands to two fingers!!!
            # future_left_hand_joints[2:5] = 0
            self.target_left_hand_joint = future_left_hand_joints

            # print('future_hand_joints----')
            # print(future_hand_joints)

            # if self.right_hand_state == "open":
            #     future_close_count = sum(np.all(joints[:5] < 0.9) for joints in future_hand_joints)
            #     if future_close_count == 6:
            #         self.set_right_hand_close()
            #         self.right_hand_state = "close"
            # else:
            #     future_open_count = sum(np.all(joints[:5] > 0.9) for joints in future_hand_joints)
            #     if future_open_count == 6:
            #         self.set_right_hand_open()
            #         self.right_hand_state = "open"
            #---------------

            mask = self.get_mask()
            state = self.get_state_hawor_mano()

            # Save data
            if self.args.save_deployment_data:
                self.record_frame(
                    state=state.copy(),
                    action=action[k].copy(),
                    top_camera=self.top_camera.copy(),
                    top_camera_depth=self.top_camera_depth[...,None].copy(),
                    mask=mask.copy(),
                    top_camera_pc=self.pc.copy()
                )
            time.sleep(0.1)



    def record_frame(self, state, action, top_camera, top_camera_depth, mask, top_camera_pc):
        """Record single frame data to buffer"""
        # Add to buffer
        self.state_buffer_save.append(state)
        self.action_buffer_save.append(action)
        self.top_camera_buffer_save.append(top_camera)
        self.top_camera_depth_buffer_save.append(top_camera_depth)
        self.mask_buffer_save.append(mask)
        self.top_camera_pc_buffer_save.append(top_camera_pc)


    def scale(self, x, lower, upper):
        """
        Scale a list of angles from [-1, 1] to a specified range [lower, upper].

        Parameters:
        x (list or np.ndarray): List of angles in the range [-1, 1].
        lower (list or np.ndarray): Lower bounds for each angle.
        upper (list or np.ndarray): Upper bounds for each angle.

        Returns:
        np.ndarray: Scaled angles.
        """
        x = np.array(x, dtype=np.float32)
        lower = np.array(lower, dtype=np.float32)
        upper = np.array(upper, dtype=np.float32)

        if len(x.shape) > 1:
            lower = np.expand_dims(lower, axis=0)  # Shape (1, 7)
            upper = np.expand_dims(upper, axis=0)  # Shape (1, 7)

        return 0.5 * (x + 1.0) * (upper - lower) + lower


    def unscale(self, x, lower, upper):
        """
        Convert a list of scaled values to [-1, 1].

        Parameters:
        x (list of float): List of scaled values.
        lower (list of float): List of lower bounds for scaling.
        upper (list of float): List of upper bounds for scaling.
        
        Returns:
        list of float: List of unscaled values.
        """
        return [(xi - lower_i) * 2 / (upper_i - lower_i) - 1 for xi, lower_i, upper_i in zip(x, lower, upper)]


    def set_left_hand_open(self):
        self.target_left_hand_joint = np.array(self.config['robot']['hands']['left']['default_open'])
    def set_left_hand_close(self):
        self.target_left_hand_joint = np.array(self.config['robot']['hands']['left']['default_close'])


    def finish_reset(self):
        # self.move_to_target_joint_angle(self.right_placement_joint, step=0.05)
        self.set_left_hand_open()
        # self.move_to_target_joint_angle(self.right_return_medium_joint, step=0.05)
        self.move_to_target_joint_angle(self.left_init_xyz_wxyz, step=0.05)

    def move_to_target_joint_angle(self, left_target_joint_angle, step=None):
        if step is None:
            step = self.config['control']['arm_trajectory']['interpolation_step']
        
        left_points_7d = np.array([
            self.left_arm.get_current_quaternion(),
            left_target_joint_angle,
        ])

        left_arm_traj_interp = cubic_spline_interpolation_7d(left_points_7d, step=step)
        for joint in left_arm_traj_interp:
            self.left_arm.move_quaternion_CANFD(joint)
            time.sleep(0.01)

        error_threshold = self.config['control']['arm_trajectory']['position_error_threshold']
        while True:
            self.left_arm.move_quaternion_CANFD(left_arm_traj_interp[-1])

            error_left = np.max(np.abs(np.array(self.left_arm.get_current_quaternion()) - left_arm_traj_interp[-1]))
            if error_left < error_threshold:
                break
            time.sleep(0.01)


    def reset_flags(self):
        self.init_low_level_control = True
        self.target_left_arm_joint = np.array(self.left_init_xyz_wxyz)[None, :]
        self.update_target = True
        self.in_post_run = False
        self.episode_start = time.time()

    
    # def prepare_head_image(self):
    #     # processed_image = preprocess_img(self.top_camera[..., ::-1])
    #     processed_image = preprocess_img(self.top_camera)
    #     base64_image = encode_image_to_base64(processed_image)
    #     image_url = f"data:image/png;base64,{base64_image}"
    #     return image_url


    def log(self, message):
        log(message, self.log_file)


    def close_episode(self):
        """Save data for the entire episode"""
        if self.args.save_deployment_data:
            # Convert lists to numpy arrays

            state_array = np.array(self.state_buffer_save)
            action_array = np.array(self.action_buffer_save)
            top_camera_array = np.array(self.top_camera_buffer_save)
            top_camera_depth_array = np.array(self.top_camera_depth_buffer_save)
            mask_array = np.array(self.mask_buffer_save)
            top_camera_pc_array = np.array(self.top_camera_pc_buffer_save)


            # Save h5 file in the current episode directory
            h5_path = os.path.join(self.current_episode_dir, "data.h5")
            
            with h5py.File(h5_path, 'w') as f:
                f.create_dataset('state', data=state_array)
                f.create_dataset('action', data=action_array)
                f.create_dataset('top_camera', data=top_camera_array)
                f.create_dataset('top_camera_depth', data=top_camera_depth_array)
                f.create_dataset('mask', data=mask_array)
                f.create_dataset('top_camera_pc', data=top_camera_pc_array)


            # self.log(f"Total number of frames in this episode: {len(self.right_cam_buffer)}.")
            
        
        self.log("Episode ends.")

        self.log_file.close()


    def close(self):
        try:
            # First set flag to stop all threads
            self.running = False
            
            # Wait for all threads to end
            if hasattr(self, 'arm_control_thread'):
                self.arm_control_thread.join(timeout=2)
            if hasattr(self, 'hand_control_thread'):
                self.hand_control_thread.join(timeout=2)
            if hasattr(self, 'camera_thread'):
                self.camera_thread.join(timeout=2)
            if hasattr(self, 'keyboard_listener_thread'):
                self.keyboard_listener_thread.join(timeout=2)
            if hasattr(self, 'check_grasp_success_thread'):
                self.check_grasp_success_thread.join(timeout=2)
            if hasattr(self, 'monitor_execution_time_thread'):
                self.monitor_execution_time_thread.join(timeout=2)

            # self.right_first_image_processor.close()
            self.third_image_processor.close()

            # Finally close robot devices
            self.set_left_hand_open()
            self.left_hand.close()
            self.left_arm.close()

        except Exception as e:
            print(f"Error during close: {str(e)}")
        finally:
            print("System shutdown complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='DP3 Inference')
    parser.add_argument('--manual', action='store_true', help='Manually select the target object.')
    parser.add_argument('--gen_attn_map', action='store_true', help='Generate attention maps.')
    parser.add_argument('--save_deployment_data', action='store_true', help='Save deployment data.')
    args = parser.parse_args()
    system = RoboticsSystem(args)
    system.run()
    system.close()

'''
python /data/Project/videopolicy/dp3/inference.py --manual

python /data/Project/videopolicy/dp3/inference.py --manual --save_deployment_data

press Enter to terminate episode
'''