import h5py
import cv2
import os
import numpy as np


# walk through original folder
#-----------------------------
original_data_dir = '/data/Project/videopolicy/robot_data/data/' 
output_dir = '/data/Project/videopolicy/robot_data/data_video/'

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