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
import cv2  

save_paths = [
    '/data/Project/videopolicy/robot_data/data/test/' 
]

target_freq = 10
target_dt = 1/target_freq

nsteps = 7*target_freq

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

    def collect_and_replay(self):
        while True:
            try:
                self.left_arm.robot.Clear_System_Err()

                self.left_arm.move_quaternion_CANFD(self.left_init_xyz_wxyz)

                self.target_left_hand_joint  = self.left_hand_default_open

                # get path
                #--------------------------------
                # 显示路径选项
                print("\n请选择数据保存路径：")
                for i, path in enumerate(save_paths):
                    print(f"{i}. {path}")



                input("\nEnter to preview")
                # preview before recording
                #-------------------------
                cv2.namedWindow('RGB and Depth', cv2.WINDOW_NORMAL)
                cv2.setWindowProperty('RGB and Depth', cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
                while True:
                    # Capture and align frames
                    color_image, depth_image = self.top_camera.capture_frame()
                    color_image = cv2.cvtColor(color_image, cv2.COLOR_BGR2RGB)

                    depth_colormap = cv2.applyColorMap(cv2.convertScaleAbs(depth_image, alpha=0.03), cv2.COLORMAP_JET)  
                    combined_image = np.hstack((cv2.cvtColor(color_image, cv2.COLOR_RGB2BGR), depth_colormap))

                    height, width, _ = color_image.shape
                    cv2.putText(combined_image, "RGB Preview", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                    cv2.putText(combined_image, "Depth Preview", (width + 10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

                    cv2.imshow('RGB and Depth', combined_image)
                    
                    # Check for 'q' key press to stop recording
                    # if cv2.waitKey(1) & 0xFF == ord('q'):
                    #     break
                    if cv2.waitKey(1) & 0xFF == 13:
                        break                        

                # Close the window after the episode ends
                cv2.destroyAllWindows()
                #-------------------------



                path_choice = input("\n请输入路径编号 (直接回车使用默认路径0): ")
                base_path = save_paths[int(path_choice) if path_choice else 0]
                print(f"选择的保存路径: {base_path}")

                if not os.path.exists(base_path):
                    os.makedirs(base_path)

                existing_numbers = []
                for f in os.listdir(base_path):
                    if f.endswith('.hdf5'):
                        try:
                            num = int(f.split('.')[0])
                            existing_numbers.append(num)
                        except (IndexError, ValueError):
                            continue
                
                next_number = max(existing_numbers + [-1]) + 1  # 如果列表为空，使用-1

                # robot_angles_path = os.path.join(base_path, f'{next_number}.txt')
                hdf5_savepath = os.path.join(base_path, f'{next_number}.hdf5')
                #--------------------------------

                # 1. 示教阶段
                #--------------------------------
                time.sleep(3)
                print("Starting teach mode for 200 steps...")
                
                self.left_arm.robot.Clear_System_Err()
                self.left_arm.robot.Start_Multi_Drag_Teach(0, 0)

                trajectory_data = np.zeros((nsteps, 13))

                step = 0    
                prev_time = time.time()
                while step < nsteps:
                    if time.time() - prev_time >= target_dt:  
                        print(step)

                        trajectory_data[step] = np.concatenate([
                                    self.left_arm.get_current_quaternion(), 
                                    self.left_hand.get_angles(),
                                    ])

                        step += 1
                        prev_time = time.time()

                    #----------------------------
                    keystep = 40
                    if step == keystep:
                        self.target_left_hand_joint  = self.config['robot']['hands']['left']['default_close']
                    #----------------------------

                self.left_arm.robot.Stop_Drag_Teach()

                # np.savetxt(robot_angles_path, trajectory_data, delimiter=',')
                #--------------------------------

                # 2. replay
                #--------------------------------
                print("\nStarting replay and data collection...")
                self.target_left_hand_joint  = self.left_hand_default_open
                
                input('Press Enter to recover init state and save data')

                self.left_arm.robot.Clear_System_Err()
                self.left_arm.move_quaternion_CANFD(self.left_init_xyz_wxyz)

                h5_file = h5py.File(hdf5_savepath, 'w')

                # 创建数据集
                for cam in [ 'top_camera_rgb']:
                    h5_file.create_dataset(cam, shape=(nsteps, 480, 640, 3), dtype='uint8')
                for cam in ['top_camera_depth']:
                    h5_file.create_dataset(cam, shape=(nsteps, 480, 640), dtype='uint16')

                # 读取轨迹数据
                h5_file.create_dataset('state', shape=(len(trajectory_data), 13), dtype='float32')   # 重放的关节角度
                h5_file.create_dataset('action', shape=(len(trajectory_data), 13), dtype='float32')  # 重放的关节角度

                prev_time = time.time()

                # replay
                user_input = input("Press Enter to start replay")
                print('replay')


                # cv2.namedWindow('RGB and Depth', cv2.WINDOW_NORMAL)
                # cv2.setWindowProperty('RGB and Depth', cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

                for i in range(len(trajectory_data)):
                    print(i)
                    cycle_start = time.time()

                    # left_arm = np.clip(trajectory_data[i, 0:7], self.dof_lower_limits, self.dof_upper_limits)
                    left_arm  = trajectory_data[i, 0:7]
                    left_hand = trajectory_data[i, 7:13]

                    teach_angles = np.concatenate([
                        left_arm,
                        left_hand,
                    ])

                    h5_file['state'][i] = teach_angles

                    # 移动机械臂
                    self.left_arm.move_quaternion_CANFD(left_arm)
                    # 设置手的角度
                    self.target_left_hand_joint = left_hand

                    actual_angles = np.concatenate([
                        self.left_arm.get_current_quaternion(),
                        self.left_hand.get_angles(),
                    ])


                    h5_file['action'][i] = actual_angles

                    # Capture from top camera
                    color_image, depth_image = self.top_camera.capture_frame()
                    color_image = cv2.cvtColor(color_image, cv2.COLOR_BGR2RGB)


                    h5_file['top_camera_rgb'][i] = color_image
                    h5_file['top_camera_depth'][i] = depth_image


                    # Visualize RGB and depth in a single window
                    # depth_colormap = cv2.applyColorMap(cv2.convertScaleAbs(depth_image, alpha=0.03), cv2.COLORMAP_JET)  
                    # combined_image = np.hstack((cv2.cvtColor(color_image, cv2.COLOR_RGB2BGR), depth_colormap))
                    # cv2.imshow('RGB and Depth', combined_image)
                    # Check for 'q' key press to stop recording
                    # if cv2.waitKey(1) & 0xFF == ord('q'):
                    #     break
                    # if cv2.waitKey(1) & 0xFF == 13:
                    #     break   


                    # 精确控制频率
                    elapsed = time.time() - cycle_start
                    if elapsed < target_dt:
                        while time.time() - cycle_start < target_dt:
                            pass  # 主动等待到达目标时间间隔
                    else:
                        print(f"Warning: Cycle {i} took {elapsed:.4f}s, longer than target {target_dt}s")

                h5_file.attrs['actual_frames'] = len(trajectory_data)
                h5_file.close()
                #--------------------------------

                print('close h5_file')
                print('hand open')
                self.target_left_hand_joint = self.left_hand_default_open
                time.sleep(2)

                print(f"\nCompleted cycle {next_number}")
                user_input = input("Press Enter to start next teaching cycle... Press Q to stop...")
                if user_input.upper() == 'Q':
                    break

            except Exception as e:
                print(f"Error: {e}")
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
    system.collect_and_replay()
    system.close()
