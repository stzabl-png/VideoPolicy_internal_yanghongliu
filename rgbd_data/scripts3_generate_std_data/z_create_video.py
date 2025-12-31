import cv2
import glob
import os

# Specify the folder path containing the images
folder_path = '/data/Project/videopolicy/rgbd_data/outputs/imgs/test/1'

# Get all PNG files in the folder and sort them by name
image_files = sorted(glob.glob(os.path.join(folder_path, '*.png')))

if not image_files:
    print("No PNG files found in the folder.")
    exit()

# Read the first image to get the dimensions
first_image = cv2.imread(image_files[0])
height, width, _ = first_image.shape

# Define the output video file
output_video = '/data/Project/videopolicy/rgbd_data/scripts3_generate_std_data/1.mp4'

# Set frames per second (adjust as needed, e.g., 10 FPS for a smooth video with few frames)
fps = 10

# Create VideoWriter object (using 'mp4v' codec for MP4)
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
video = cv2.VideoWriter(output_video, fourcc, fps, (width, height))

# Add each image as a frame to the video
for image_file in image_files:
    img = cv2.imread(image_file)
    video.write(img)

# Release the video writer
video.release()

print(f"Video created successfully: {output_video}")