import yaml
import os
import sys
sys.path.append('/data/Project/videopolicy')
from robot_libs.realman_arm_module import ArmControl

class LeftArmController:
    def __init__(self):
        # Load configuration
        self.config = self.load_config()

        # Initialize left arm
        self.left_arm = ArmControl(ip=self.config['robot']['arms']['left']['ip'])
        self.left_arm.robot.Clear_System_Err()
        pose = self.left_arm.get_current_quaternion()
        print(pose)

    def load_config(self):
        """Load system configuration from YAML file"""
        config_path = os.path.join('/data/Project/videopolicy/inference_utils/config.yaml')
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    
    def close(self):
        """Clean up resources"""
        self.left_arm.robot.Stop_Drag_Teach()
        self.left_arm.close()
        print("left arm controller shutdown")

if __name__ == "__main__":
    # controller = RightArmController()
    controller = LeftArmController()

# forearm extends horizontally forward: [-0.16989, 0.33946499, -0.126991, 0.58692482, -0.59320206, -0.40414635, -0.37456147]

# imitate human hand: [-0.215902,  0.30300501, -0.042923,  0.47150225, -0.70702297, -0.17249946, -0.49804427]

