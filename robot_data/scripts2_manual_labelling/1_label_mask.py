import h5py
import numpy as np
import cv2
import os
from pathlib import Path
from tqdm import tqdm
import logging
import gc
import torch
from segment_anything import sam_model_registry, SamPredictor

from cutie.inference.inference_core import InferenceCore
from cutie.utils.get_default_model import get_default_model

from matplotlib import pyplot as plt
from torchvision.transforms.functional import to_tensor
import argparse



logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)



is_preview = 1



def save_mask(mask, h5_path, mask_label_dir, hdf5_dir):
    """保存mask到对应的npy文件"""
    rel_path = os.path.relpath(h5_path, hdf5_dir)
    mask_path = os.path.join(mask_label_dir, rel_path).replace('.hdf5', '.npy')
    os.makedirs(os.path.dirname(mask_path), exist_ok=True)
    np.save(mask_path, mask)
    logger.info(f"Mask saved to: {mask_path}")
    return mask_path

def load_mask(h5_path, mask_label_dir, hdf5_dir):
    """尝试加载已存在的mask"""
    rel_path = os.path.relpath(h5_path, hdf5_dir)
    mask_path = os.path.join(mask_label_dir, rel_path).replace('.hdf5', '.npy')
    if os.path.exists(mask_path):
        logger.info(f"Found existing mask: {mask_path}")
        return np.load(mask_path)
    return None


def get_bbox_points(frame, window_name="Annotation"):
    """
    使用OpenCV获取边界框的两个点
    
    Controls:
    - Left Click: Select points
    - R: Reset points
    - Enter: Confirm points
    - ESC: Skip file
    
    Returns:
    tuple: ((x1,y1), (x2,y2)) or None if skipped
    """
    points = []
    frame_copy = frame.copy()
    
    def mouse_callback(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 2:
            points.append((x, y))
            # 画点和当前的框
            cv2.circle(frame_copy, (x, y), 5, (0, 255, 0), -1)
            if len(points) == 2:
                cv2.rectangle(frame_copy, points[0], points[1], (0, 255, 0), 2)
    
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 800, 800)
    cv2.setMouseCallback(window_name, mouse_callback)
    
    while True:
        img_display = frame_copy.copy()
        # 添加说明文字
        cv2.putText(img_display, 
                f"Points: {len(points)}/2 | R: Reset | Enter: Confirm", 
                (10, 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        # print(f"Points: {len(points)}/2 | R: Reset | Enter: Confirm")
        cv2.imshow(window_name, cv2.cvtColor(img_display, cv2.COLOR_BGR2RGB))
        key = cv2.waitKey(1) & 0xFF
        

        if key == ord('r'):  # Reset
            points = []
            frame_copy = frame.copy()
        elif key == 13 and len(points) == 2:  # Enter
            cv2.destroyWindow(window_name)
            return points
        elif key == 27:  # ESC键：exit
            raise KeyboardInterrupt
    return None

def preview_video(frames, title="Video Preview", speed_multiplier=2):
    """
    使用OpenCV显示视频预览，支持播放控制
    
    Parameters:
    frames (np.ndarray): Video frames of shape (T, H, W, C)
    title (str): Window title
    speed_multiplier (int): Playback speed multiplier
    
    Controls:
    - SPACE: Pause/Resume
    - R: Restart video
    - Enter: Continue processing
    - ESC: Skip this file
    
    Returns:
    bool: True if user wants to skip this file, False to continue processing
    """
    frame_idx = 0
    playing = True
    delay = int(1000 / (30 * speed_multiplier))  # 基础延迟30fps


    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(title, 800, 800)

    while True:
        if playing:
            frame = frames[frame_idx].copy()

            # 添加进度条和控制说明
            total_frames = len(frames)
            progress = int(((frame_idx+1) / total_frames) * 100)
            
            # 添加控制说明文字
            info_text = f"Frame: {frame_idx+1}/{total_frames} ({progress}%)"
            controls_text = "SPACE: Play/Pause | R: Restart | Enter: Continue | S: Skip"

            # 在图像上添加文字
            cv2.putText(frame, info_text, (10, 10),  # Changed from 30 to 10
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            cv2.putText(frame, controls_text, (10, 30),  # Changed from 60 to 30
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            # print(info_text)
            # print(controls_text)

            cv2.imshow(title, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) )
            
            if frame_idx < len(frames) - 1:
                frame_idx += 1
            else:
                playing = False  # 播放结束后暂停
        else:
            # 暂停时显示当前帧
            cv2.imshow(title, cv2.cvtColor(frames[frame_idx], cv2.COLOR_BGR2RGB) )
        
        key = cv2.waitKey(delay if playing else 0) & 0xFF
        
        if key == ord(' '):  # 空格键：暂停/继续
            playing = not playing
        elif key == ord('r'):  # R键：重新开始
            frame_idx = 0
            playing = True
        # elif key == ord('q'):  # Q键：继续处理
        elif key == 13:  # Enter键：继续处理
            cv2.destroyWindow(title)
            return False
        elif key == ord('s'):  # S键：跳过文件
            cv2.destroyWindow(title)
            return True
        elif key == 27:  # ESC键：exit
            raise KeyboardInterrupt
    
    cv2.destroyWindow(title)
    return False


def confirm_mask(frame, mask):
    """Display mask for confirmation and handle user input"""
    preview = frame.copy()
    mask_overlay = preview.copy()
    # mask_overlay[mask] = [30, 144, 255]
    mask_overlay[mask] = [255, 144, 30]
    preview = cv2.addWeighted(preview, 0.7, mask_overlay, 0.6, 0)
    
    window_name = "Confirm Mask"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 800, 800)


    # 添加控制说明文字
    controls_text = "R: Restart | Enter: Confirm"

    cv2.putText(preview, controls_text, (10, 10),  
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    # print(controls_text)
    cv2.imshow(window_name, cv2.cvtColor(preview, cv2.COLOR_BGR2RGB) )
    
    key = cv2.waitKey(0) & 0xFF
    cv2.destroyWindow(window_name)

    if key == 13:  # Enter key to confirm
        return True
    elif key == ord('r'):   
        return False
    elif key == 27:  # ESC键：exit
        raise KeyboardInterrupt



def process_single_h5(h5_path, sam_predictor, mask_label_dir, mask_track_dir, hdf5_dir):
    """Process single HDF5 file with keypoints"""
    with h5py.File(h5_path, 'r') as h5_file:
        top_camera = h5_file['top_camera_rgb'][:].copy()
        top_camera_depth = h5_file['top_camera_depth'][:].copy()
    
    first_frame = top_camera[0]

    height, width = top_camera.shape[1:3]  
    print(height, width)  # 480 640


    existing_mask = load_mask(h5_path, mask_label_dir, hdf5_dir)
    if existing_mask is not None:
        best_mask = existing_mask
        logger.info("Using existing mask")
    else:
        sam_predictor = SamPredictor(sam)
        
        sam_predictor.set_image(first_frame)
        confirmed = False
        
        while not confirmed:
            try:
                # Mask annotation
                points = get_bbox_points(first_frame)
                (x1, y1), (x2, y2) = points
                bbox = np.array([min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)])
                masks, scores, _ = sam_predictor.predict(box=bbox, multimask_output=True)
                best_mask = masks[np.argmax(scores)]
                
                if confirm_mask(first_frame, best_mask):
                    # processed_masks.append(current_mask.astype(np.uint8))

                    confirmed = True
            except KeyboardInterrupt:
                raise
        
        # save_mask and load_mask are general for saving a single mask or a seires of mask
        print('best_mask')
        print(best_mask.shape)
        # (480, 640)
        save_mask(best_mask, h5_path, mask_label_dir, hdf5_dir)

    # CUTIE
    #------
    mask = torch.from_numpy(best_mask.astype('uint8')).cuda()
    objects = np.unique(best_mask.astype('uint8'))
    objects = objects[objects != 0].tolist()
    processed_masks = []
    with torch.no_grad():
        # 初始化第一帧
        first_tensor = to_tensor(first_frame).cuda().float()
        output_prob = processor.step(first_tensor, mask, objects=objects)
        init_mask = processor.output_prob_to_mask(output_prob)
        processed_masks.append(init_mask.cpu().numpy().astype(np.uint8))

        # 处理后续帧
        for frame in top_camera[1:]:
            image_tensor = to_tensor(frame).cuda().float()
            output_prob = processor.step(image_tensor)
            mask = processor.output_prob_to_mask(output_prob)
            mask_np = mask.cpu().numpy().astype(np.uint8)
            processed_masks.append(mask_np)
        processed_masks = np.array(processed_masks, dtype=np.uint8)
    #------
 
    # Save processed_masks
    rel_path = os.path.relpath(h5_path, hdf5_dir)
    track_path = os.path.join(mask_track_dir, rel_path).replace('.hdf5', '.npy')
    os.makedirs(os.path.dirname(track_path), exist_ok=True)
    np.save(track_path, processed_masks)
    logger.info(f"Processed masks saved to: {track_path}")

    torch.cuda.empty_cache()
    gc.collect()


if __name__ == "__main__":
    os.environ['HDF5_USE_FILE_LOCKING'] = 'FALSE'

    parser = argparse.ArgumentParser()
    parser.add_argument('--mask_label_dir', default='robot_data/labels/mask', type=str)
    parser.add_argument('--mask_track_dir', default='robot_data/labels/mask_processed', type=str)
    args = parser.parse_args()

    # init SAM
    sam_checkpoint = "/home/zhangjiayuan/Downloads/a_important/sam_vit_h_4b8939.pth"
    model_type = "vit_h"
    device = "cuda"
    sam = sam_model_registry[model_type](checkpoint=sam_checkpoint)
    sam.to(device=device)
    sam_predictor = SamPredictor(sam)

    # init CUTIE
    cutie = get_default_model()
    processor = InferenceCore(cutie, cfg=cutie.cfg)
    processor.max_internal_size = -1
 

    hdf5_dir = '/data/Project/videopolicy/robot_data/data/' 
    data_name_list = os.listdir(hdf5_dir)
    data_name_list.sort()
    print(data_name_list)

    for data_name in data_name_list:

        input_folder     = hdf5_dir + data_name

        # 递归收集所有HDF5文件
        h5_files = []
        logger.info(f"开始在 {input_folder} 中搜索HDF5文件...")
        for root, dirs, files in os.walk(input_folder):
            for file in files:
                if file.endswith('.hdf5'):
                    full_path = os.path.join(root, file)
                    h5_files.append(full_path)
        # h5_files.sort()  # resulting order: 0 1 10 11 12 
        h5_files.sort(key=lambda x: int(os.path.basename(x).split('.')[0]))
        
        # 打印找到的所有文件路径
        logger.info(f"找到 {len(h5_files)} 个HDF5文件:")
        for idx, file_path in enumerate(h5_files, 1):
            logger.info(f"{idx}. {file_path}")
        logger.info("\n是否继续处理? (按Enter继续，Ctrl+C退出)")
        input()
        
        try:
            total_files = len(h5_files)
            processed_files = 0
            skipped_files = 0
            
            # 处理所有文件
            for h5_path in tqdm(h5_files):
                logger.info(f"\n正在处理: {h5_path}")
                
                # 以只读模式打开文件预览
                with h5py.File(h5_path, 'r', libver='latest', swmr=True) as h5_file:
                    top_camera = h5_file['top_camera_rgb'][:].copy()
                
                # preview video
                if is_preview:
                    # logger.info("Previewing video - 'r' to replay, 'q' to continue, ESC to skip")
                    should_skip = preview_video(
                        top_camera, 
                        title=f"Preview: {Path(h5_path).name}",
                        speed_multiplier=2
                    )
                    # print('should_skip done')
                    
                    if should_skip:
                        logger.info(f"Skipping and deleting file: {h5_path}")
                        # 删除相关文件
                        try:
                            os.remove(h5_path)
                            mask_path = os.path.join(args.mask_label_dir, os.path.relpath(h5_path, hdf5_dir)).replace('.hdf5', '.npy')
                            if os.path.exists(mask_path):
                                os.remove(mask_path)
                            track_path = os.path.join(args.mask_track_dir, os.path.relpath(h5_path, hdf5_dir)).replace('.hdf5', '.npy')
                            if os.path.exists(track_path):
                                os.remove(track_path)
                        except Exception as e:
                            logger.error(f"Error deleting files: {e}")
                        skipped_files += 1
                        continue
                
                # process h5
                process_single_h5(h5_path, sam_predictor, args.mask_label_dir, args.mask_track_dir, hdf5_dir)
                processed_files += 1
                
                # except Exception as e:
                #     logger.error(f"Error processing {h5_path}: {e}")
                #     skipped_files += 1
                #     continue

                # print('Press any key to continue')
                # input()
            
            logger.info(f"""
            处理完成:
            - 总文件数: {total_files}
            - 成功处理: {processed_files}
            - 跳过文件: {skipped_files}
            """)
            
        except Exception as e:
            logger.error(f"处理过程中出错: {e}")
            import traceback
            logger.error(traceback.format_exc())