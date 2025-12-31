import numpy as np
import yaml
import os
import sys
sys.path.append('/data/Project/videopolicy')
from robot_libs.realman_arm_module import ArmControl
import time

# class RightArmController:
#     def __init__(self):
#         # Load configuration
#         self.config = self.load_config()
        
#         # Arm initialization
#         self.right_init_qpos = self.config['robot']['arms']['right']['init_qpos']
#         self.dof_lower_limits = self.config['robot']['dof_limits']['lower']
#         self.dof_upper_limits = self.config['robot']['dof_limits']['upper']
#         self.right_init_qpos = np.clip(self.right_init_qpos, self.dof_lower_limits, self.dof_upper_limits)
        
#         # Initialize right arm
#         self.right_arm = ArmControl(ip=self.config['robot']['arms']['right']['ip'])
#         self.right_arm.robot.Clear_System_Err()
        
#     def load_config(self):
#         """Load system configuration from YAML file"""
#         config_path = os.path.join('/data/Project/videopolicy/inference_utils/config.yaml')
#         with open(config_path, 'r') as f:
#             return yaml.safe_load(f)
    
#     def move_to_init_position(self):
#         """Move arm to initial position"""
#         print("Moving to initial position...")
#         self.right_arm.move_joint(self.right_init_qpos, speed=1)
#         time.sleep(2)
#         print("Current joint angles:", self.right_arm.get_current_joint())
   
#     def close(self):
#         """Clean up resources"""
#         self.right_arm.robot.Stop_Drag_Teach()
#         self.right_arm.close()
#         print("Right arm controller shutdown")





class LeftArmController:
    def __init__(self):
        # Load configuration
        self.config = self.load_config()
        
        # Arm initialization
        self.left_init_qpos = self.config['robot']['arms']['left']['init_qpos']
        self.dof_lower_limits = self.config['robot']['dof_limits']['lower']
        self.dof_upper_limits = self.config['robot']['dof_limits']['upper']
        self.left_init_qpos = np.clip(self.left_init_qpos, self.dof_lower_limits, self.dof_upper_limits)
        
        # Initialize left arm
        self.left_arm = ArmControl(ip=self.config['robot']['arms']['left']['ip'])
        self.left_arm.robot.Clear_System_Err()
        
    def load_config(self):
        """Load system configuration from YAML file"""
        config_path = os.path.join('/data/Project/videopolicy/inference_utils/config.yaml')
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    
    def move_to_init_position(self):
        """Move arm to initial position"""
        print("Moving to initial position...")
        self.left_arm.move_joint(self.left_init_qpos, speed=1)
        time.sleep(2)
        print("Current joint angles:", self.left_arm.get_current_joint())
   
    def close(self):
        """Clean up resources"""
        self.left_arm.robot.Stop_Drag_Teach()
        self.left_arm.close()
        print("left arm controller shutdown")




if __name__ == "__main__":
    # controller = RightArmController()
    controller = LeftArmController()
    
    # Initialize and test
    controller.move_to_init_position()
    
    # Simple movement test
    print("\nStarting simple movement test...")
    # controller.simple_movement_test()
    
    print("\nTest completed successfully!")