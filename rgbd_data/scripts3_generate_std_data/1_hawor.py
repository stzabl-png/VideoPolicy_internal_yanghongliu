import h5py
import cv2
import os
import numpy as np
import subprocess


# walk through original folder
#-----------------------------
original_data_dir = '/data/Project/videopolicy/rgbd_data/data/' 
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
outputs_dir = 'rgbd_data/outputs'
imgs_dir = outputs_dir + '/imgs'
depth_base_dir = outputs_dir + '/depth'  # Renamed for clarity
hawor_base_dir = outputs_dir + '/hawor'  # Renamed for clarity
#-----------------------------


# extract imgs from hdf5
#-----------------------
for file_path in file_paths:
    casename = os.path.splitext(os.path.basename(file_path))[0]
    print(casename)
    scene_relative_path = os.path.relpath(file_path, original_data_dir)
    img_subdir = os.path.join(os.path.dirname(scene_relative_path), casename)
    img_dir = os.path.join(imgs_dir, img_subdir)
    os.makedirs(img_dir, exist_ok=True)

    depth_subdir = os.path.join(os.path.dirname(scene_relative_path), casename)
    depth_dir = os.path.join(depth_base_dir, depth_subdir)  # Use base, avoid override
    os.makedirs(depth_dir, exist_ok=True)

    hawor_subdir = os.path.join(os.path.dirname(scene_relative_path), casename)
    hawor_dir = os.path.join(hawor_base_dir, hawor_subdir)  # Use base, avoid override
    os.makedirs(hawor_dir, exist_ok=True)

    hdf5_path = file_path
    with h5py.File(hdf5_path, 'r') as h5_file:
        top_color = h5_file['top_camera_rgb']
        num_frames = top_color.shape[0]
        # num_frames = 3
        for i in range(num_frames):
            cv2.imwrite(os.path.join(img_dir, f'{i:05d}.png'), 
                        cv2.cvtColor(top_color[i], cv2.COLOR_RGB2BGR))

        top_depth = h5_file['top_camera_depth']
        for i in range(num_frames):
            np.save(os.path.join(depth_dir, f'{i:05d}.npy'), 
                    top_depth[i])
            
        cam_K = h5_file['meta']['cam_K']
        focal = (cam_K[0,0]+cam_K[1,1])/2
        print('focal', focal)
        with open(os.path.join(hawor_dir, 'est_focal.txt'), 'w') as file:
            file.write(str(focal))
#-----------------------


# Find all leaf directories containing .png files
image_dirs = []
for root, dirs, files in os.walk(imgs_dir):
    if any(file.endswith('.png') for file in files):
        image_dirs.append(root)
image_dirs.sort(key=lambda x: int(os.path.basename(x)))


# To do: this needs to be parallelized 

# Run HaWoR demo
for img_dir in image_dirs:
    print('img_dir----------------', img_dir)
    scene_relative_path = os.path.relpath(img_dir, imgs_dir)
    cmd = [
        'python', 'rgbd_data/thirdparty/HaWoR/demo.py',
        '--outputs_dir', f'{outputs_dir}',
        '--scene_name', scene_relative_path,
        '--video_path', img_dir,
        '--vis_mode', 'world'
    ]
    env = os.environ.copy()
    env['CUDA_VISIBLE_DEVICES'] = '0'
    subprocess.run(cmd, env=env, check=True)