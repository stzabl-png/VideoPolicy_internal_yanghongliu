import h5py
import cv2
import os
import numpy as np


# walk through original folder
#-----------------------------
original_data_dir = '/data/Project/videopolicy/rgbd_data/data/' 
output_dir = '/data/Project/videopolicy/rgbd_data/data_low_frequency/'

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

# downsampling
#-------------
for file_path in file_paths:
    casename = os.path.splitext(os.path.basename(file_path))[0]
    print(casename)
    scene_relative_path = os.path.relpath(file_path, original_data_dir)
    img_subdir = os.path.join(os.path.dirname(scene_relative_path), casename)
    output_hdf5_path = os.path.join(output_dir, img_subdir + '.hdf5')
    os.makedirs(os.path.dirname(output_hdf5_path), exist_ok=True)

    # read data and reduce frequency for top_camera_depth and top_camera_rgb give the current frequency and target frequency 
    hdf5_path = file_path
    with h5py.File(hdf5_path, 'r') as h5_file:
        top_color = h5_file['top_camera_rgb']
        top_depth = h5_file['top_camera_depth']
        num_frames, height, width, _ = top_color.shape

        current_fps = 30
        target_fps = 10
        interval = current_fps // target_fps
        
        # Select frames at the specified interval
        selected_indices = np.arange(0, num_frames, interval)
        
        # Create new HDF5 file
        with h5py.File(output_hdf5_path, 'w') as out_file:
            # Copy all other datasets and groups
            def copy_items(name, obj):
                if name in ['top_camera_rgb', 'top_camera_depth']:
                    return
                if isinstance(obj, h5py.Dataset):
                    out_file.create_dataset(name, data=obj[:])
                elif isinstance(obj, h5py.Group):
                    out_file.create_group(name)
            
            h5_file.visititems(copy_items)
            
            # Add downsampled RGB and depth
            downsampled_rgb = top_color[selected_indices]
            out_file.create_dataset('top_camera_rgb', data=downsampled_rgb)
            
            downsampled_depth = top_depth[selected_indices]
            out_file.create_dataset('top_camera_depth', data=downsampled_depth)