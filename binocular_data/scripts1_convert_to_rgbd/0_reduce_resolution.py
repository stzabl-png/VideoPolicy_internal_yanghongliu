'''

This is the data structure of /data/Project/videopolicy/binocular_data/data/grasping/0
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

you need to write a python code to read the data, and then reduce the resolution to given resolution, e.g., 480*640.
you need to save the results as the same data structure as the original files, with meta data rescaled 

an example metadata.json of original data:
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


you need to traverse all the data, where grasping and 0 may vary. and you need to save the resulting rgbd data in the corresponding folder, for example: /data/Project/videopolicy/binocular_data/data_low_resolution/grasping/0/. you can achieve these by refering 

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

you have to make sure that all operations are conducted within /data/Project/videopolicy/binocular_data/

'''

import cv2
import os
import numpy as np
import json
import shutil

# walk through original folder
#-----------------------------
original_data_dir = '/data/Project/videopolicy/binocular_data/data/' 
output_dir = '/data/Project/videopolicy/binocular_data/data_low_resolution/'

packnames = os.listdir(original_data_dir)
print(packnames)
packnames.sort()
print(packnames)
episode_dirs = []
for packname in packnames:
    pack_dir = os.path.join(original_data_dir, packname)
    for root, dirs, files in os.walk(pack_dir):
        if 'metadata.json' in files:
            episode_dirs.append(root)
episode_dirs.sort(key=lambda x: os.path.basename(x))
print(episode_dirs)

#-----------------------------

# process images and metadata
#-----------------------
new_width = 640
new_height = 480

for episode_dir in episode_dirs:
    print('episode_dir', episode_dir)
    relative_path = os.path.relpath(episode_dir, original_data_dir)
    output_episode_dir = os.path.join(output_dir, relative_path)
    os.makedirs(output_episode_dir, exist_ok=True)

    # load metadata
    metadata_path = os.path.join(episode_dir, 'metadata.json')
    with open(metadata_path, 'r') as f:
        meta = json.load(f)

    orig_width = meta['image_width']
    orig_height = meta['image_height']
    scale_w = new_width / orig_width
    scale_h = new_height / orig_height

    # process ego_left/rgb
    left_in_dir = os.path.join(episode_dir, 'ego_left/rgb')
    left_out_dir = os.path.join(output_episode_dir, 'ego_left/rgb')
    os.makedirs(left_out_dir, exist_ok=True)
    left_images = [f for f in os.listdir(left_in_dir) if f.endswith('.jpg')]
    left_images.sort(key=lambda x: int(os.path.splitext(x)[0]))
    for img_name in left_images:
        print(img_name)
        img_path = os.path.join(left_in_dir, img_name)
        out_path = os.path.join(left_out_dir, img_name)
        image = cv2.imread(img_path)
        resized = cv2.resize(image, (new_width, new_height))
        cv2.imwrite(out_path, resized)

    # process ego_right/rgb
    right_in_dir = os.path.join(episode_dir, 'ego_right/rgb')
    right_out_dir = os.path.join(output_episode_dir, 'ego_right/rgb')
    os.makedirs(right_out_dir, exist_ok=True)
    right_images = [f for f in os.listdir(right_in_dir) if f.endswith('.jpg')]
    right_images.sort(key=lambda x: int(os.path.splitext(x)[0]))
    for img_name in right_images:
        print(img_name)
        img_path = os.path.join(right_in_dir, img_name)
        out_path = os.path.join(right_out_dir, img_name)
        image = cv2.imread(img_path)
        resized = cv2.resize(image, (new_width, new_height))
        cv2.imwrite(out_path, resized)

    # copy language_instruction.json
    shutil.copy(os.path.join(episode_dir, 'language_instruction.json'), output_episode_dir)

    # copy timestamps.npy
    shutil.copy(os.path.join(episode_dir, 'timestamps.npy'), output_episode_dir)

    # update metadata
    meta['image_width'] = new_width
    meta['image_height'] = new_height

    # left intrinsics
    meta['left']['fx'] *= scale_w
    meta['left']['fy'] *= scale_h
    meta['left']['cx'] *= scale_w
    meta['left']['cy'] *= scale_h
    meta['left']['K'][0][0] = meta['left']['fx']
    meta['left']['K'][0][2] = meta['left']['cx']
    meta['left']['K'][1][1] = meta['left']['fy']
    meta['left']['K'][1][2] = meta['left']['cy']

    # right intrinsics
    meta['right']['fx'] *= scale_w
    meta['right']['fy'] *= scale_h
    meta['right']['cx'] *= scale_w
    meta['right']['cy'] *= scale_h
    meta['right']['K'][0][0] = meta['right']['fx']
    meta['right']['K'][0][2] = meta['right']['cx']
    meta['right']['K'][1][1] = meta['right']['fy']
    meta['right']['K'][1][2] = meta['right']['cy']

    # rectification P1
    meta['rectification']['P1'][0][0] *= scale_w
    meta['rectification']['P1'][0][2] *= scale_w
    meta['rectification']['P1'][1][1] *= scale_h
    meta['rectification']['P1'][1][2] *= scale_h

    # rectification P2
    meta['rectification']['P2'][0][0] *= scale_w
    meta['rectification']['P2'][0][2] *= scale_w
    meta['rectification']['P2'][0][3] *= scale_w  # scale tx
    meta['rectification']['P2'][1][1] *= scale_h
    meta['rectification']['P2'][1][2] *= scale_h

    # Q matrix
    meta['Q'][0][3] *= scale_w  # -cx
    meta['Q'][1][3] *= scale_h  # -cy
    meta['Q'][2][3] *= scale_w  # f (assuming fx used)
    # Q[3][2] unchanged (1/baseline)
    # Q[3][3] is 0, unchanged

    # save updated metadata
    output_metadata_path = os.path.join(output_episode_dir, 'metadata.json')
    with open(output_metadata_path, 'w') as f:
        json.dump(meta, f, indent=4)
#-----------------------