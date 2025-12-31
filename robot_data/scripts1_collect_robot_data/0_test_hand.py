import yaml
import os
import sys
sys.path.append('/data/Project/videopolicy')
from robot_libs.aoyi_hand_module_modbus import Hand
import time

def load_config():
    """Load hand configuration from YAML file"""
    config_path = os.path.join('/data/Project/videopolicy/inference_utils/config.yaml')
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def test_hand(hand_side):
    """Test opening a single hand"""
    # Load configuration
    config = load_config()
    
    # Get hand parameters from config
    hand_config = config['robot']['hands'][hand_side]
    hand_port = hand_config['port']
    open_position = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    close_position = [0.5, 0.5, 0.5, 0.5, 0.5, 1.0] #hand_config['default_close']
    # Initialize hand
    print(f"Connecting to {hand_side} hand on port {hand_port}...")
    hand = Hand(port=hand_port)
    
    try:
        # Test opening hand
        print(f"Opening {hand_side} hand to position: {open_position}")
        hand.set_angles(open_position)

        # Test closing hand
        print(f"Closing {hand_side} hand to position: {close_position}")
        hand.set_angles(close_position)
        time.sleep(1)

        print(f"Opening {hand_side} hand to position: {open_position}")
        hand.set_angles(open_position)
        


        # Verify opening
        current_angles = hand.get_angles()
        print(f"Current {hand_side} hand angles: {current_angles}")
        


    except Exception as e:
        print(f"Error during {hand_side} hand test: {e}")
        
    finally:
        # Clean up
        print(f"Closing {hand_side} hand connection")
        hand.close()

if __name__ == "__main__":
    # Test right left hand first

     test_hand('left')

    #  test_hand('right')
    






    