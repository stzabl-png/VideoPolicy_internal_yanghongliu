'''
├── ego_left
│   │   └── rgb
│       │   (Showing first 3 of 204 items)
│       ├── 0.jpg
│       ├── 1.jpg
│       └── 2.jpg
├── ego_right
│   │   └── rgb
│       │   (Showing first 3 of 204 items)
│       ├── 0.jpg
│       ├── 1.jpg
│       └── 2.jpg
├── language_instruction.json
├── metadata.json
└── timestamps.npy
This is the data structure of /data/Project/videopolicy/binocular_data/data/grasping/0
you need to read the data, and then obtain rgbd data.
you need to save the results in hdf5 files, with meta data copied and saved in a key 'meta'

your hdf5 should have the following data structure
Root
├── meta
│   ├── cam_K (Dataset, shape=(3, 3), dtype=float64)
│   └── resolution (Dataset, shape=(2,), dtype=int64)
├── top_camera_depth (Dataset, shape=(n, 480, 640), dtype=uint16)
└── top_camera_rgb (Dataset, shape=(n, 480, 640, 3), dtype=uint8)
but it should adapt to different resolutions


an example metadata.json:
{
    "image_width": 1280,
    "image_height": 960,
    "baseline_m": 0.060240714130679274,
    "calibration_file_source": "stereo_calib.npz",
    "target_fps": 30.0,
    "measured_fps": null,
    "left": {
        "K": [
            [
                849.0615859650256,
                0.0,
                698.3503454789684
            ],
            [
                0.0,
                849.1944749803083,
                512.7230526007605
            ],
            [
                0.0,
                0.0,
                1.0
            ]
        ],
        "distortion": [
            [
                -0.42414055785893867,
                0.25427466650580677,
                -0.0003646721275351297,
                -0.0005790513805744218,
                -0.1063118260060349
            ]
        ],
        "fx": 849.0615859650256,
        "fy": 849.1944749803083,
        "cx": 698.3503454789684,
        "cy": 512.7230526007605
    },
    "right": {
        "K": [
            [
                849.7296761145539,
                0.0,
                699.9851886408485
            ],
            [
                0.0,
                850.3921055642128,
                515.6581311991216
            ],
            [
                0.0,
                0.0,
                1.0
            ]
        ],
        "distortion": [
            [
                -0.40990324421949986,
                0.2124519078210951,
                5.578180680085383e-05,
                -8.03204125343801e-05,
                -0.06586083021443077
            ]
        ],
        "fx": 849.7296761145539,
        "fy": 850.3921055642128,
        "cx": 699.9851886408485,
        "cy": 515.6581311991216
    },
    "extrinsics": {
        "R": [
            [
                0.9999363500329044,
                0.0007660193176305414,
                0.011256513548956919
            ],
            [
                -0.0007263409941017994,
                0.9999935107312103,
                -0.0035285867183558932
            ],
            [
                -0.011259143468005063,
                0.003520186056686101,
                0.9999304175683892
            ]
        ],
        "T": [
            [
                -0.06024024614704937
            ],
            [
                -0.00012166608945038809
            ],
            [
                0.0002039129221092021
            ]
        ]
    },
    "rectification": {
        "R1": [
            [
                0.9999652268475139,
                0.0027737499988176708,
                0.007864566532514914
            ],
            [
                -0.002759836721039585,
                0.99999460848546,
                -0.0017794103756302725
            ],
            [
                -0.007869459770117401,
                0.0017576435804104555,
                0.9999674906175554
            ]
        ],
        "R2": [
            [
                0.9999922314395395,
                0.00201966545726081,
                -0.0033849685391642574
            ],
            [
                -0.0020136758268996754,
                0.9999964026380227,
                0.0017719539152109994
            ],
            [
                0.0033885351163215516,
                -0.0017651239203577411,
                0.9999927010570183
            ]
        ],
        "P1": [
            [
                1024.8957323618808,
                0.0,
                587.6861343383789,
                0.0
            ],
            [
                0.0,
                1024.8957323618808,
                431.375919342041,
                0.0
            ],
            [
                0.0,
                0.0,
                1.0,
                0.0
            ]
        ],
        "P2": [
            [
                1024.8957323618808,
                0.0,
                587.6861343383789,
                -61.74045082696524
            ],
            [
                0.0,
                1024.8957323618808,
                431.375919342041,
                0.0
            ],
            [
                0.0,
                0.0,
                1.0,
                0.0
            ]
        ]
    },
    "Q": [
        [
            1.0,
            0.0,
            0.0,
            -587.6861343383789
        ],
        [
            0.0,
            1.0,
            0.0,
            -431.375919342041
        ],
        [
            0.0,
            0.0,
            0.0,
            1024.8957323618808
        ],
        [
            0.0,
            0.0,
            16.600068814435286,
            -0.0
        ]
    ]
}


you need to traverse all the data, where grasping and 0 may vary. and you need to save the resulting rgbd data in the corresponding folder, for example: /data/Project/videopolicy/binocular_data/data_rgbd/grasping/0.hdf5. you can achieve these by refering 
you have to make sure that all operations are conducted within /data/Project/videopolicy/binocular_data/

import h5py
import cv2
import os
import numpy as np


# walk through original folder
#-----------------------------
original_data_dir = '/data/Project/videopolicy/rgbd_data/data/' 
output_dir = '/data/Project/videopolicy/rgbd_data/data_video/'

packnames = os.listdir(original_data_dir)
print(packnames)
packnames.sort()
print(packnames)  # ['test']
file_paths = []
for packname in packnames:
    hdf5_dir = original_data_dir + packname
    for root, dirs, files in os.walk(hdf5_dir):
        for file in files:
            if file.endswith('.hdf5') and os.path.splitext(file)[0].isdigit():
                full_path = os.path.join(root, file)
                print('full_path', full_path)
                file_paths.append(full_path)
    # file_paths.sort()
    file_paths.sort(key=lambda x: int(os.path.basename(x).split('.')[0]))
print(file_paths)  # ['/data/Project/videopolicy/rgbd_data/data/test/0.hdf5']

#-----------------------------

# extract imgs from hdf5 and convert to mp4
#-----------------------
for file_path in file_paths:
    casename = os.path.splitext(os.path.basename(file_path))[0]
    print(casename)
    scene_relative_path = os.path.relpath(file_path, original_data_dir)
    img_subdir = os.path.join(os.path.dirname(scene_relative_path), casename)
    video_path = os.path.join(output_dir, img_subdir + '.mp4')
    os.makedirs(os.path.dirname(video_path), exist_ok=True)

    hdf5_path = file_path
    with h5py.File(hdf5_path, 'r') as h5_file:
        top_color = h5_file['top_camera_rgb']
        num_frames, height, width, _ = top_color.shape
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        fps = 30  # Assuming 30 FPS; adjust if needed
        writer = cv2.VideoWriter(video_path, fourcc, fps, (width, height))
        for i in range(num_frames):
            frame = top_color[i]
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        writer.release()
#-----------------------

you need to try to use the above template, because it is used in many of my codes 

'''

import h5py
import cv2
import os
import numpy as np
import json
import glob

# -----------------------------
# Configuration
# -----------------------------
input_root_dir = '/data/Project/videopolicy/binocular_data/data/'
output_root_dir = '/data/Project/videopolicy/binocular_data/data_rgbd/'

def load_images_from_folder(folder_path):
    """Reads all jpg images in a folder sorted numerically."""
    # Pattern matching 0.jpg, 1.jpg, etc.
    search_path = os.path.join(folder_path, "*.jpg")
    files = glob.glob(search_path)
    # Sort by the integer value of the filename (0, 1, 2, 10...)
    files.sort(key=lambda x: int(os.path.basename(x).split('.')[0]))
    
    images = []
    for f in files:
        img = cv2.imread(f)
        if img is not None:
            images.append(img)
    return np.array(images)

def process_stereo_scene(scene_path, output_path):
    """
    Reads left/right images and metadata, computes rectification and depth,
    and saves to HDF5.
    """
    meta_path = os.path.join(scene_path, 'metadata.json')
    if not os.path.exists(meta_path):
        print(f"Skipping {scene_path}: No metadata.json found")
        return

    # 1. Load Metadata
    with open(meta_path, 'r') as f:
        meta = json.load(f)

    # Extract Resolutions
    w, h = meta['image_width'], meta['image_height']
    
    # Extract Calibration Matrices
    K_left = np.array(meta['left']['K'])
    D_left = np.array(meta['left']['distortion'])
    K_right = np.array(meta['right']['K'])
    D_right = np.array(meta['right']['distortion'])
    
    # Rectification Matrices
    R1 = np.array(meta['rectification']['R1'])
    R2 = np.array(meta['rectification']['R2'])
    P1 = np.array(meta['rectification']['P1'])
    P2 = np.array(meta['rectification']['P2'])
    Q = np.array(meta['Q'])

    # 2. Prepare Rectification Maps
    # We use these to map raw pixels to rectified pixels
    map1x, map1y = cv2.initUndistortRectifyMap(K_left, D_left, R1, P1, (w, h), cv2.CV_32FC1)
    map2x, map2y = cv2.initUndistortRectifyMap(K_right, D_right, R2, P2, (w, h), cv2.CV_32FC1)

    # 3. Load Raw Images
    left_img_dir = os.path.join(scene_path, 'ego_left/rgb')
    right_img_dir = os.path.join(scene_path, 'ego_right/rgb')
    
    raw_left = load_images_from_folder(left_img_dir)
    raw_right = load_images_from_folder(right_img_dir)
    
    if len(raw_left) == 0 or len(raw_left) != len(raw_right):
        print(f"Skipping {scene_path}: Image mismatch or empty. L:{len(raw_left)} R:{len(raw_right)}")
        return

    num_frames = len(raw_left)
    
    # Initialize containers
    # RGB will be saved as uint8 (0-255)
    # Depth will be saved as uint16 (millimeters)
    rectified_rgb_storage = np.zeros((num_frames, h, w, 3), dtype=np.uint8)
    depth_storage = np.zeros((num_frames, h, w), dtype=np.uint16)

    # 4. Setup Stereo Matcher (SGBM is standard for this)
    # Note: Parameters might need fine-tuning depending on the specific texture of objects
    min_disp = 0
    num_disp = 16 * 10 # Must be divisible by 16
    stereo = cv2.StereoSGBM_create(
        minDisparity=min_disp,
        numDisparities=num_disp,
        blockSize=5,
        P1=8 * 3 * 5**2,
        P2=32 * 3 * 5**2,
        disp12MaxDiff=1,
        uniquenessRatio=10,
        speckleWindowSize=100,
        speckleRange=32
    )

    print(f"Processing {num_frames} frames for {os.path.basename(scene_path)}...")

    for i in range(num_frames):
        print(i)
        imgL = raw_left[i]
        imgR = raw_right[i]

        # A. Rectify Images
        # We only strictly need to save the Left Rectified RGB, as depth maps align to the Left Rectified camera
        rect_imgL = cv2.remap(imgL, map1x, map1y, cv2.INTER_LINEAR)
        rect_imgR = cv2.remap(imgR, map2x, map2y, cv2.INTER_LINEAR)
        
        # Save Rectified RGB (Convert BGR to RGB for HDF5 storage)
        rectified_rgb_storage[i] = cv2.cvtColor(rect_imgL, cv2.COLOR_BGR2RGB)

        # B. Compute Disparity
        # SGBM returns 16-bit fixed point disparity (multiplied by 16)
        disparity_fixed = stereo.compute(rect_imgL, rect_imgR).astype(np.float32) / 16.0

        # C. Reproject to 3D (Depth)
        # cv2.reprojectImageTo3D returns (x, y, z) in meters usually
        points_3d = cv2.reprojectImageTo3D(disparity_fixed, Q)
        depth_map = points_3d[:, :, 2] # Extract Z channel

        # D. Clean and Convert Depth
        # Filter out bad depth values (infinite or negative)
        depth_map[depth_map < 0] = 0
        depth_map[depth_map > 10] = 0 # arbitrary max clip distance (10m)
        
        # Convert Meters to Millimeters for uint16 storage
        depth_mm = (depth_map * 1000).astype(np.uint16)
        depth_storage[i] = depth_mm

    # 5. Save to HDF5
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    with h5py.File(output_path, 'w') as f:
        # Create groups
        meta_group = f.create_group('meta')
        
        # Save Camera Matrix (K)
        # IMPORTANT: Since we rectified the image, we must use P1 (left projection matrix)
        # as the new Camera Matrix, not the original raw 'K'.
        new_K = P1[:3, :3] # Take top-left 3x3 of the 3x4 projection matrix
        meta_group.create_dataset('cam_K', data=new_K, dtype='float64')
        
        # Save Resolution
        meta_group.create_dataset('resolution', data=np.array([h, w]), dtype='int64')
        
        # Save Data
        f.create_dataset('top_camera_depth', data=depth_storage, dtype='uint16', chunks=True, compression="gzip")
        f.create_dataset('top_camera_rgb', data=rectified_rgb_storage, dtype='uint8', chunks=True, compression="gzip")
        
    print(f"Saved: {output_path}")

# -----------------------------
# Directory Walker (Based on your Template)
# -----------------------------

# Get the list of task categories (e.g., "grasping", "pushing")
packnames = os.listdir(input_root_dir)
packnames.sort()
print(f"Found Categories: {packnames}")

folder_paths = []

for packname in packnames:
    pack_dir = os.path.join(input_root_dir, packname)
    if not os.path.isdir(pack_dir):
        continue
        
    # Walk through the directory to find specific data folders (0, 1, 2...)
    # Instead of looking for .hdf5, we look for folders containing metadata.json
    for root, dirs, files in os.walk(pack_dir):
        if 'metadata.json' in files:
            # Check if this folder name is a digit (like '0', '1')
            if os.path.basename(root).isdigit():
                folder_paths.append(root)

# Sort based on the integer value of the folder name and parent folder
# This ensures grasping/0 comes before grasping/10
folder_paths.sort(key=lambda x: (os.path.dirname(x), int(os.path.basename(x))))

print(f"Found {len(folder_paths)} scenes to process.")

# -----------------------------
# Main Processing Loop
# -----------------------------

for scene_folder in folder_paths:
    # 1. Determine Output Filename
    # input: /data/.../data/grasping/0
    # output needed: /data/.../data_rgbd/grasping/0.hdf5
    
    # relative path: grasping/0
    rel_path = os.path.relpath(scene_folder, input_root_dir)
    
    # construct output path
    output_hdf5_path = os.path.join(output_root_dir, rel_path + '.hdf5')
    
    # 2. Process
    process_stereo_scene(scene_folder, output_hdf5_path)

print("All processing complete.")