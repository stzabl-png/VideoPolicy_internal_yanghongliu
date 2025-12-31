import cv2
import h5py
import numpy as np


root_dir = '/data/Project/videopolicy/dp3/logs/test/20251213_093240'
h5_path = root_dir+'/data.h5'

# Define the output video file
output_video = root_dir+'/output.mp4'

# Set frames per second (adjust as needed, e.g., 10 FPS for a smooth video)
fps = 10

# Load the images from the HDF5 file
with h5py.File(h5_path, 'r') as f:
    images = f['top_camera'][:]  # Assuming 'top_camera_rgb' is the dataset key containing the image array

# Assuming images is a numpy array of shape (num_frames, height, width, 3) in RGB format
# Get dimensions from the first image
height, width = images.shape[1:3]

# Create VideoWriter object (using 'mp4v' codec for MP4)
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
video = cv2.VideoWriter(output_video, fourcc, fps, (width, height))

# Add each image as a frame to the video, converting RGB to BGR
for img in images:
    img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    video.write(img_bgr)

# Release the video writer
video.release()

print(f"Video created successfully: {output_video}")