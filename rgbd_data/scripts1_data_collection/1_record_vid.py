import numpy as np
import pyrealsense2 as rs  # Added for direct RealSense access
import time
import h5py
import os
import cv2  



save_paths = [
    'rgbd_data/data/test/'
]


target_freq = 30
target_dt = 1/target_freq

nsteps = 30*100


class CameraRecorder:
    def __init__(self):
        # Initialize the pipeline directly
        self.pipeline = rs.pipeline()
        self.config = rs.config()
        self.config.enable_device("135122078474")
        self.config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
        self.config.enable_stream(rs.stream.color, 640, 480, rs.format.rgb8, 30)
        self.pipeline.start(self.config)
        self.align = rs.align(rs.stream.color)
        # Get intrinsics from aligned color frame
        frames = self.pipeline.wait_for_frames()
        aligned_frames = self.align.process(frames)
        color_frame = aligned_frames.get_color_frame()
        intrinsics = color_frame.profile.as_video_stream_profile().get_intrinsics()
        H, W = intrinsics.height, intrinsics.width
        self.resolution = np.array([H, W])
        self.cam_K = np.array([
            [intrinsics.fx, 0, intrinsics.ppx],
            [0, intrinsics.fy, intrinsics.ppy],
            [0, 0, 1]
        ])
        print('cam_K')
        print(self.cam_K)

    def collect_data(self):
        while True:
            # Show path options
            print("\nSelect data save path:")
            for i, path in enumerate(save_paths):
                print(f"{i}. {path}")

                input("\nEnter to preview")
                # preview before recording
                #-------------------------
                cv2.namedWindow('RGB and Depth', cv2.WINDOW_NORMAL)
                cv2.setWindowProperty('RGB and Depth', cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
                while True:
                    # Capture and align frames
                    frames = self.pipeline.wait_for_frames()
                    aligned_frames = self.align.process(frames)
                    color_frame = aligned_frames.get_color_frame()
                    depth_frame = aligned_frames.get_depth_frame()
                    
                    color_image = np.asanyarray(color_frame.get_data())
                    depth_image = np.asanyarray(depth_frame.get_data())
                    
                    depth_colormap = cv2.applyColorMap(cv2.convertScaleAbs(depth_image, alpha=0.03), cv2.COLORMAP_JET)  
                    combined_image = np.hstack((cv2.cvtColor(color_image, cv2.COLOR_RGB2BGR), depth_colormap))

                    height, width, _ = color_image.shape
                    cv2.putText(combined_image, "RGB Preview", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
                    cv2.putText(combined_image, "Depth Preview", (width + 10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

                    cv2.imshow('RGB and Depth', combined_image)
                    
                    # Check for 'q' key press to stop recording
                    # if cv2.waitKey(1) & 0xFF == ord('q'):
                    #     break
                    if cv2.waitKey(1) & 0xFF == 13:
                        break                        

                # Close the window after the episode ends
                cv2.destroyAllWindows()
                #-------------------------



            path_choice = input("\nEnter path number (press Enter for default path 0): ")
            
            # time.sleep(1)

            base_path = save_paths[int(path_choice) if path_choice else 0]
            print(f"Selected save path: {base_path}")

            if not os.path.exists(base_path):
                os.makedirs(base_path)

            # Prepare HDF5 file
            existing_numbers = []
            for f in os.listdir(base_path):
                if f.endswith('.hdf5'):
                    try:
                        num = int(f.split('.')[0])
                        existing_numbers.append(num)
                    except (IndexError, ValueError):
                        continue
            next_number = max(existing_numbers + [-1]) + 1
            save_path = os.path.join(base_path, f'{next_number}.hdf5')
            print(f"Data will be saved to: {save_path}")

            with h5py.File(save_path, 'w') as h5_file:
                # Create resizable datasets
                h5_color = h5_file.create_dataset(
                    'top_camera_rgb',
                    shape=(0, 480, 640, 3),
                    maxshape=(None, 480, 640, 3),
                    dtype='uint8'
                )
                h5_depth = h5_file.create_dataset(
                    'top_camera_depth',
                    shape=(0, 480, 640),
                    maxshape=(None, 480, 640),
                    dtype='uint16'
                )
                # Save meta information
                meta = h5_file.create_group('meta')
                meta.create_dataset('resolution', data=self.resolution)
                meta.create_dataset('cam_K', data=self.cam_K)
 
                step = 0
                prev_time = time.time()


                cv2.namedWindow('RGB and Depth', cv2.WINDOW_NORMAL)
                cv2.setWindowProperty('RGB and Depth', cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
                
                while step < nsteps:

                    if time.time() - prev_time >= target_dt: 
                        print(step)

                        # Capture and align frames
                        frames = self.pipeline.wait_for_frames()
                        aligned_frames = self.align.process(frames)
                        color_frame = aligned_frames.get_color_frame()
                        depth_frame = aligned_frames.get_depth_frame()
                        
                        if not depth_frame or not color_frame:
                            continue  # Skip if frames are not available
                        
                        color_image = np.asanyarray(color_frame.get_data())
                        depth_image = np.asanyarray(depth_frame.get_data())
  
                        new_size = step + 1
                        h5_color.resize(new_size, axis=0)
                        h5_depth.resize(new_size, axis=0)
                        
                        h5_color[step] = color_image
                        h5_depth[step] = depth_image
                        

                        # Visualize RGB and depth in a single window
                        depth_colormap = cv2.applyColorMap(cv2.convertScaleAbs(depth_image, alpha=0.03), cv2.COLORMAP_JET)  
                        combined_image = np.hstack((cv2.cvtColor(color_image, cv2.COLOR_RGB2BGR), depth_colormap))
                        cv2.imshow('RGB and Depth', combined_image)
                        
                        # Check for 'q' key press to stop recording
                        # if cv2.waitKey(1) & 0xFF == ord('q'):
                        #     break
                        if cv2.waitKey(1) & 0xFF == 13:
                            break                        
                        step += 1
                        prev_time = time.time()

                        # print(f"Saved image {step}")

                # Close the window after the episode ends
                cv2.destroyAllWindows()

                # Save metadata
                h5_file.attrs['total_images'] = step
                print(f"\nRecording stopped. Total images saved: {step}")
                print(f"File saved to: {save_path}")

    def close(self):
        self.pipeline.stop()

if __name__ == "__main__":
    recorder = CameraRecorder()
    try:
        recorder.collect_data()
    finally:
        recorder.close()
        cv2.destroyAllWindows()  # Clean up OpenCV windows