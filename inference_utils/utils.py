# Standard library imports
import base64
import socket
import sys
import time
from contextlib import contextmanager
from datetime import datetime
from io import BytesIO
from urllib.parse import urlparse

# Third-party library imports
import numpy as np
from omegaconf import OmegaConf
from PIL import Image, ImageColor, ImageDraw, ImageFont
from scipy.interpolate import CubicSpline

def clear_input_buffer():
    # Clear input buffer using different methods for better compatibility
    try:
        # For Windows
        import msvcrt
        while msvcrt.kbhit():
            msvcrt.getch()
    except ImportError:
        # For Unix/Linux/MacOS
        import termios
        termios.tcflush(sys.stdin, termios.TCIFLUSH)
    except Exception:
        # Fallback method
        while select.select([sys.stdin], [], [], 0.0)[0]:
            sys.stdin.read(1)

@contextmanager
def timer(name, log_file = None):
    start = datetime.now()
    yield
    end = datetime.now()
    log(f"Execution time of <{name}>: {(end - start).total_seconds():.2f} second(s).", log_file)


def log(message, log_file = None):
    timestamp = time.strftime("[%Y-%m-%d %H:%M:%S]")
    full_message = f"{timestamp} {message}"
    if log_file is not None:
        log_file.write(f"{full_message}\n")
        log_file.flush()
    print(full_message)


def load_config(main_config_path, task_config_path):
    """
    Load main configuration file and its referenced configuration files

    Args:
        config_path: Configuration file root directory
        config_name: Main configuration file name (without .yaml)
    """

    # Create default configuration
    default_cfg = OmegaConf.create({
        "hydra": {
            "job": {
                "num": 0,  # Provide default value
                "override_dirname": "${name}"
            }
        }
    })

    # Load main configuration file
    cfg = OmegaConf.load(main_config_path)

    # Merge default configuration
    cfg = OmegaConf.merge(default_cfg, cfg)
    task_cfg = OmegaConf.load(task_config_path)
    cfg["task"] = task_cfg

    # Parse all variable references
    OmegaConf.resolve(cfg)

    return cfg


def encode_image_to_base64(image):
    if isinstance(image, Image.Image):
        image_pil = image
    elif isinstance(image, np.ndarray):
        image_pil = Image.fromarray(image)
    else:
        raise ValueError(f"Invalid image type: {type(image)}")
    
    buffer = BytesIO()
    image_pil.save(buffer, format='PNG')
    image_bytes = buffer.getvalue()
    base64_str = base64.b64encode(image_bytes).decode('utf-8')
    return base64_str


def decode_base64_to_image(base64_string):
    padding = 4 - (len(base64_string) % 4)
    if padding != 4:
        base64_string += '=' * padding
    if 'base64,' in base64_string:
        base64_string = base64_string.split('base64,')[1]
    img_data = base64.b64decode(base64_string)
    bytes_io = BytesIO(img_data)
    image = Image.open(bytes_io)
    if image.mode != 'RGB':
        image = image.convert('RGB')
    return np.array(image)


def plot_bounding_boxes(im, 
    bounding_boxes: list, 
    input_width: int=None, 
    input_height: int=None
) -> Image.Image:
    """
    Plots bounding boxes on an image with markers for each a name, using PIL, normalized coordinates, and different colors.

    Args:
        im: str or PIL.Image.Image - Image path or loaded PIL image object
        bounding_boxes: A list of bounding boxes containing the name of the object
         and their positions in normalized [x1 y1 x2 y2] format.
         (0,0) ----width------>
            |  +------------+
            |  |(x1,y1)     |
            |  |    bbox    |
            height |            |
            |  |     (x2,y2)|
            |  +------------+
            v
    """

    # Load the image
    if isinstance(im, str):
        img = Image.open(im).copy() 
    elif isinstance(im, Image.Image):
        img = im.copy()
    elif isinstance(im, np.ndarray):
        img = Image.fromarray(im.astype('uint8')).copy()
    else:
        raise TypeError("Input 'im' must be either a file path (str) or a PIL Image object")

    width, height = img.size
    draw = ImageDraw.Draw(img)

    additional_colors = [colorname for (colorname, colorcode) in ImageColor.colormap.items()]

    # Define a list of colors
    colors = [
    'red', 'green', 'blue', 'yellow', 'orange', 'pink', 'purple', 'brown', 
    'gray', 'beige', 'turquoise', 'cyan', 'magenta', 'lime', 'navy', 'maroon', 'teal',
    'olive', 'coral', 'lavender', 'violet', 'gold', 'silver',
    ] + additional_colors

    
    if type(bounding_boxes) == dict:
       bounding_boxes = [bounding_boxes]
    # Iterate over the bounding boxes
    for i, bounding_box in enumerate(bounding_boxes):
      # Select a color from the list
      color = colors[i % len(colors)]

      # Convert normalized coordinates to absolute coordinates
     
      abs_x1 = int(bounding_box["bbox_2d"][0]/input_width * width)
      abs_y1 = int(bounding_box["bbox_2d"][1]/input_height * height)
      abs_x2 = int(bounding_box["bbox_2d"][2]/input_width * width)
      abs_y2 = int(bounding_box["bbox_2d"][3]/input_height * height)
      

      if abs_x1 > abs_x2:
        abs_x1, abs_x2 = abs_x2, abs_x1

      if abs_y1 > abs_y2:
        abs_y1, abs_y2 = abs_y2, abs_y1

      # Draw the bounding box
      draw.rectangle(
          ((abs_x1, abs_y1), (abs_x2, abs_y2)), outline=color, width=4
      )

      # Draw the text
      """
        Text here
        (0,0) ------> x positive direction
        |
        |
        ↓ 
        y positive direction
        """
      if "label" in bounding_box:
        font = ImageFont.truetype("NotoSansCJK-Regular.ttc", size=15)

        text = bounding_box["label"]
        # Get text size
        text_bbox = draw.textbbox((0, 0), text, font=font)
        # text_height = text_bbox[3] - text_bbox[1] # Height of text box
        padding = 20  # Padding between text and bounding box

        # Determine text position
        if abs_y1  - padding > 0:
            # If there's enough space above, place text above the bounding box
            text_y = abs_y1 - padding
        else:
            # If not enough space above, place text below the bounding box
            text_y = abs_y2 + padding

        draw.text((abs_x1 - 35, text_y), bounding_box["label"], fill=color, font=font)

    # Display the image
    # img.show()
    return img


def preprocess_img(image):
    height, width = image.shape[:2]
    processed_image = np.ones_like(image) * 255
    
    # Calculate crop area based on image ratio
    h_start = int(height * 0.0)
    h_end = int(height * 0.55)
    w_start = int(width * 0.4)
    w_end = int(width * 0.9)
    
    processed_image[h_start:h_end, w_start:w_end] = image[h_start:h_end, w_start:w_end]
    return processed_image


def cubic_spline_interpolation_7d(points, step=0.01):
    # Ensure input points have correct dimensions and quantity
    assert points.shape[1] == 7, "Input points must be 7-dimensional"
    num_points = points.shape[0]

    # Build time variable
    t = np.linspace(0, 1, num_points)
    
    # Create cubic spline interpolation for each dimension
    cs_list = [CubicSpline(t, points[:, i]) for i in range(7)]
    
    # Generate interpolation points
    t_interp = np.arange(0, 1, step)
    interpolated_points = np.array([cs(t_interp) for cs in cs_list]).T

    return interpolated_points


def get_start_command():
    # Clear input buffer
    sys.stdin.flush()
    while True:
        user_input = input("Press <Enter> to start, <q> to quit.")
        if user_input == 'q':
            return False
        elif user_input == '':
            return True
        else:
            print("Invalid input. Please press <Enter> or <q>.")


def show_mask(mask, ax, color):
    color_rgba = np.array(color)
    h, w = mask.shape[-2:]
    mask_image = mask.reshape(h, w, 1) * color_rgba.reshape(1, 1, -1)
    ax.imshow(mask_image)


def update_array(existing_array, new_array):
    # Create new array to store updated data
    updated_array = np.empty_like(existing_array)

    # Move the previous array's last item to the second position
    for i in range(0, existing_array.shape[0]):
        if i < existing_array.shape[0]-1:
            updated_array[i, ...] = existing_array[i+1, ...]
        else:
            # Add new array to the last position of the first dimension
            updated_array[i, ...] = new_array

    return updated_array


def check_url(url: str, timeout: int = 5) -> bool:
    """
    Check if URL is accessible
    
    Args:
        url: URL to check
        timeout: Timeout in seconds
    
    Returns:
        bool: Whether URL is accessible
    """
    try:
        parsed_url = urlparse(url)
        host = parsed_url.hostname
        port = parsed_url.port or (443 if parsed_url.scheme == 'https' else 80)
        
        # Try to establish socket connection
        socket.create_connection((host, port), timeout=timeout)
        return True
        
    except Exception as e:
        print(f"Unable to connect to URL: {url}")
        return False