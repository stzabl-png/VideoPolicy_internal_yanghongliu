import numpy as np
# import copy
import sys
sys.path.append('/data/Project/videopolicy')
from robot_libs.aoyi_hand_module_modbus import Hand
from robot_libs.realman_arm_module import ArmControl
from robot_libs.realsense_image_module import Image
import time
import h5py
import threading
import os
import yaml
from lib.utils.transformation import *
from lib.utils.transformation_hand import *

base2cam = np.loadtxt('/data/Project/videopolicy/robot_data/base2cam.txt')
cam2base = get_inverse_transformation(base2cam)
coord_transform_base2cam = cam2base
coord_transform_cam2base = base2cam

target_freq = 10
target_dt = 1/target_freq

nsteps = 70

class RoboticsSystem:
    def __init__(self):
        
        # load config
        self.config = self.load_inference_config()
        # arm
        self.left_init_xyz_wxyz  = self.config['robot']['arms']['left']['init_xyz_wxyz']       

        # hand
        self.left_hand_default_open   = self.config['robot']['hands']['left']['default_open']
        self.left_hand_default_close  = self.config['robot']['hands']['left']['default_close']

        # start arm and hand
        self.left_hand  = Hand(port=self.config['robot']['hands']['left']['port'])
        self.left_arm   = ArmControl(ip=self.config['robot']['arms']['left']['ip'])

        # start camera
        self.top_camera = Image(self.config['cameras']['third']['sn'])

        # init hand
        self.target_left_hand_joint  = self.left_hand_default_open

        # 启动手控制线程
        threading.Thread(target=self.low_level_hand_control, daemon=True).start()

        # init arm
        self.left_arm.robot.Clear_System_Err()
        self.left_arm.move_quaternion_CANFD(self.left_init_xyz_wxyz)


    def load_inference_config(self):
        config_path = os.path.join('/data/Project/videopolicy/inference_utils/config.yaml')
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)

    def replay(self):
        while True:
            self.left_arm.robot.Clear_System_Err()

            self.left_arm.move_quaternion_CANFD(self.left_init_xyz_wxyz)
            time.sleep(2)
            self.target_left_hand_joint  = self.left_hand_default_open


            # Path to the HDF5 file
            file_path = '/data/Project/videopolicy/robot_data/scripts3_convert_to_training_data/inference.hdf5'

            # Open the HDF5 file in read mode
            with h5py.File(file_path, 'r') as f:
                # Check if 'state' key exists
                # Extract the 'state' dataset (assuming it's a dataset; adjust if it's a group)
                trajectory_data = f['action'][:]  # Load into memory as a numpy array

            print(trajectory_data.shape)

            # replay
            user_input = input("Press Enter to start replay")
            print('replay')
            for i in range(len(trajectory_data)):
                print(i)
                cycle_start = time.time()

                # left_arm = np.clip(trajectory_data[i, 0:7], self.dof_lower_limits, self.dof_upper_limits)
                left_arm  = trajectory_data[i, 0:7]
                left_hand_mano = trajectory_data[i, 7:52]

                # 移动机械臂
                # Transform action
                left_arm[:7] = transform_hawor2realman(left_arm[:7], coord_transform_cam2base)
                left_hand = mano2dex(left_hand_mano)


                self.left_arm.move_quaternion_CANFD(left_arm)
                # 设置手的角度
                self.target_left_hand_joint = left_hand

                # 精确控制频率
                elapsed = time.time() - cycle_start
                if elapsed < target_dt:
                    while time.time() - cycle_start < target_dt:
                        pass  # 主动等待到达目标时间间隔
                else:
                    print(f"Warning: Cycle {i} took {elapsed:.4f}s, longer than target {target_dt}s")

            self.target_left_hand_joint = self.left_hand_default_open
            time.sleep(2)

            user_input = input("Press Enter to start next cycle... Press Q to stop...")
            if user_input.upper() == 'Q':
                break



    def low_level_hand_control(self):
        while True:
            self.left_hand.set_angles(self.target_left_hand_joint)
            time.sleep(0.1)

    def close(self):
        self.target_left_hand_joint = self.left_hand_default_open
        self.left_hand.set_angles(self.target_left_hand_joint)
        self.left_arm.robot.Stop_Drag_Teach()
        self.left_hand.close()
        self.left_arm.close()

if __name__ == "__main__":
    system = RoboticsSystem()
    system.replay()
    system.close()
