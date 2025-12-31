import sys
import os
sys.path.insert(0, os.path.dirname(__file__) + '/../..')

import argparse
import numpy as np
from glob import glob
sys.path.append('rgbd_data/thirdparty/HaWoR/lib')
from lib.pipeline.tools import detect_track
from natsort import natsorted
import subprocess


def extract_frames(video_path, output_folder):
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    command = [
        'ffmpeg',               
        '-i', video_path,       
        '-vf', 'fps=30',         
        '-start_number', '0',
        os.path.join(output_folder, '%04d.jpg')  
    ]

    subprocess.run(command, check=True)


def detect_track_video(args):
    img_folder = args.video_path
    # print('img_folder', img_folder)

    root = args.outputs_dir + '/hawor' # os.path.dirname(file)

    output_folder = f'{root}/{args.scene_name}'
    # print('output_folder', output_folder)
    # rgbd_data/outputs/hawor/test/0

    # img_folder = f'{seq_folder}/extracted_images'
    os.makedirs(output_folder, exist_ok=True)
    print(f'Running detect_track on {img_folder} ...')

    ##### Extract Frames #####
    imgfiles = natsorted(glob(f'{img_folder}/*.png'))
    # print('imgfiles', imgfiles)    


    # print(imgfiles[:10])
    if len(imgfiles) > 0:
        print("Skip extracting frames")
    # else:
    #     _ = extract_frames(file, img_folder)
    

    ##### Detection + Track #####
    print('Detect and Track ...')

    start_idx = 0
    end_idx = len(imgfiles)

    if os.path.exists(f'{output_folder}/tracks_{start_idx}_{end_idx}/model_boxes.npy'):
        print(f'{output_folder}/tracks_{start_idx}_{end_idx}/model_boxes.npy')
        print(f"skip track for {start_idx}_{end_idx}")
        return start_idx, end_idx, output_folder, imgfiles
    os.makedirs(f"{output_folder}/tracks_{start_idx}_{end_idx}", exist_ok=True)
    print(f"{output_folder}/tracks_{start_idx}_{end_idx}")
    print('imgfiles---------------------------------', imgfiles)
    boxes_, tracks_ = detect_track(imgfiles, thresh=0.2)
    np.save(f'{output_folder}/tracks_{start_idx}_{end_idx}/model_boxes.npy', boxes_)
    np.save(f'{output_folder}/tracks_{start_idx}_{end_idx}/model_tracks.npy', tracks_)

    return start_idx, end_idx, output_folder, imgfiles

if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument("--img_focal", type=float)
    parser.add_argument("--video_path", type=str, default='')
    parser.add_argument("--input_type", type=str, default='file')
    args = parser.parse_args()

    detect_track_video(args)