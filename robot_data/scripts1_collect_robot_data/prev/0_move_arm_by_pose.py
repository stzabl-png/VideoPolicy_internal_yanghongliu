import numpy as np
import yaml
import os
import sys
sys.path.append('/data/Project/videopolicy')
from robot_libs.realman_arm_module import ArmControl
import time
from lib.utils.transformation import *

class LeftArmController:
    def __init__(self):
        # Load configuration
        self.config = self.load_config()
        
        # Arm initialization
        self.left_init_xyzrpy = self.config['robot']['arms']['left']['init_xyzrpy']
        
        # Initialize left arm
        self.left_arm = ArmControl(ip=self.config['robot']['arms']['left']['ip'])
        self.left_arm.robot.Clear_System_Err()
        
    def load_config(self):
        config_path = os.path.join('/data/Project/videopolicy/inference_utils/config.yaml')
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    
    def move_to_init_position(self):
        self.left_quaternion = np.zeros(7)
        self.left_quaternion[ :3] = self.left_init_xyzrpy[ :3] 
        self.left_quaternion[3: ] = euler_to_quaternion(self.left_init_xyzrpy[3: ])
        
        self.left_arm.move_quaternion_CANFD(self.left_quaternion)
        time.sleep(2)
   
    def close(self):
        self.left_arm.robot.Stop_Drag_Teach()
        self.left_arm.close()


if __name__ == "__main__":
    controller = LeftArmController()
    controller.move_to_init_position()
    