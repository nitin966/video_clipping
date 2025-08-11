# video_pipeline.py
#
# A script to implement the video processing pipeline described in the
# "Training Video Foundation Models with NVIDIA NeMo" paper.
#
# This pipeline does the following:
# 1. Splits a video into smaller clips based on scene changes.
# 2. Merges adjacent clips that are semantically similar using CLIP embeddings.
# 3. Generates a descriptive caption for each final clip using a Vision-Language Model.
#
# Required libraries:
# pip install scenedetect[opencv] transformers torch Pillow ffmpeg-python

import os
import subprocess
import torch
from scenedetect import open_video, SceneManager
from scenedetect.detectors import ContentDetector
from scenedetect.scene_manager import save_images
from transformers import CLIPProcessor, CLIPModel, BlipProcessor, BlipForConditionalGeneration
from PIL import Image
import shutil

# --- CONFIGURATION ---
# Adjust these parameters to your needs.

# Input video file
INPUT_VIDEO_PATH = "input.mp4" 

# Directory to save the final processed clips and captions
OUTPUT_DIR = "final_clips"

# Temporary directory for intermediate files (will be created and deleted)
TEMP_DIR = "temp_processing"

# --- SCENE DETECTION PARAMETERS ---
# Threshold for detecting a scene change. Higher values mean fewer, longer scenes.
# A good starting point is between 25 and 35.
SCENE_DETECTOR_THRESHOLD = 30.0

# --- CLIP MERGING PARAMETERS ---
# Cosine similarity threshold for merging clips.
# Clips with similarity ABOVE this value will be merged.
# A good starting point is between 0.85 and 0.95.
SIMILARITY_THRESHOLD = 0.90

# --- MODEL SELECTION ---
# You can swap these with other compatible models from the Hugging Face Hub.
CLIP_MODEL_ID = "openai/clip-vit-base-patch32"
CAPTION_MODEL_ID = "Salesforce/blip-image-captioning-large"

# --- HELPER FUNCTIONS ---

def get_device():
    """Checks for CUDA GPU and returns the appropriate torch device."""
    if torch.cuda.is_available():
        print("CUDA device found. Using GPU.")
        return "cuda"
    print("No CUDA device found. Using CPU.")
    return "cpu"

def extract_middle_frame(video_path, output_image_path):
    """Extracts the middle frame of a video using ffmpeg."""
    try:
        # Get video duration
        ffprobe_cmd = [
            'ffprobe', '-v', 'error', '-show_entries', 'format=duration',
            '-of', 'default=noprint_wrappers=1:nokey=1', video_path
        ]
        duration_str = subprocess.check_output(ffprobe_cmd).decode('utf-8').strip()
        duration = float(duration_str)
        
        # Calculate middle point
        middle_time = duration / 2.0
        
        # Extract frame
        ffmpeg_cmd = [
            'ffmpeg', '-y', '-ss', str(middle_time), '-i', video_path,
            '-vframes', '1', output_image_path
        ]
        subprocess.run(ffmpeg_cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        return True
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        print(f"Error extracting middle frame from {video_path}: {e}")
        return False

def get_image_embedding(image_path, model, processor, device):
    """Generates a CLIP embedding for a given image."""
    try:
        image = Image.open(image_path).convert("RGB")
        inputs = processor(images=image, return_tensors="pt").to(device)
        with torch.no_grad():
            image_features = model.get_image_features(**inputs)
        # Normalize the features
        image_features = image_features / image_features.norm(p=2, dim=-1, keepdim=True)
        return image_features
    except Exception as e:
        print(f"Error generating embedding for {image_path}: {e}")
        return None

# --- PIPELINE STEPS ---

def step_1_split_video_into_scenes(video_path, output_dir):
    """Uses PySceneDetect to split video into clips based on content changes."""
    print("\n--- Step 1: Splitting video into scenes ---")
    if not os.path.exists(video_path):
        print(f"Error: Input video not found at {video_path}")
        return []

    try:
        video = open_video(video_path)
        scene_manager = SceneManager()
        scene_manager.add_detector(ContentDetector(threshold=SCENE_DETECTOR_THRESHOLD))
        scene_manager.detect_scenes(video=video, show_progress=True)
        scene_list = scene_manager.get_scene_list()

        if not scene_list:
            print("No scenes detected. The whole video will be treated as one clip.")
            # Copy the original video as the only clip
            clip_path = os.path.join(output_dir, "scene-001.mp4")
            shutil.copy(video_path, clip_path)
            return [clip_path]

        # Use ffmpeg to split the video based on the detected scenes
        # This is more reliable than the built-in split_video_ffmpeg command for some environments
        scene_paths = []
        for i, scene in enumerate(scene_list):
            start_time = scene[0].get_seconds()
            end_time = scene[1].get_seconds()
            duration = end_time - start_time
            output_filename = os.path.join(output_dir, f"scene-{i+1:03d}.mp4")
            
            ffmpeg_cmd = [
                'ffmpeg', '-y', '-ss', str(start_time), '-i', video_path,
                '-t', str(duration), '-c', 'copy', output_filename
            ]
            print(f"Creating clip: {output_filename}")
            subprocess.run(ffmpeg_cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            scene_paths.append(output_filename)
            
        print(f"Successfully split video into {len(scene_list)} clips.")
        return sorted(scene_paths) # Ensure clips are in order
    except Exception as e:
        print(f"An error occurred during scene splitting: {e}")
        return []


def step_2_merge_similar_clips(clip_paths, temp_dir, device):
    """Merges adjacent clips if their middle frames are semantically similar."""
    print("\n--- Step 2: Merging similar clips ---")
    if len(clip_paths) < 2:
        print("Not enough clips to merge. Skipping.")
        return clip_paths

    print("Loading CLIP model for similarity analysis...")
    clip_model = CLIPModel.from_pretrained(CLIP_MODEL_ID).to(device)
    clip_processor = CLIPProcessor.from_pretrained(CLIP_MODEL_ID)
    
    merged_clips = []
    current_clip_group = [clip_paths[0]]

    for i in range(len(clip_paths) - 1):
        clip1_path = current_clip_group[-1]
        clip2_path = clip_paths[i+1]

        # Extract middle frames
        frame1_path = os.path.join(temp_dir, "frame1.jpg")
        frame2_path = os.path.join(temp_dir, "frame2.jpg")

        if not extract_middle_frame(clip1_path, frame1_path) or not extract_middle_frame(clip2_path, frame2_path):
            print(f"Could not extract frames. Appending {clip2_path} as a separate clip.")
            merged_clips.append(current_clip_group)
            current_clip_group = [clip2_path]
            continue

        # Get embeddings
        embedding1 = get_image_embedding(frame1_path, clip_model, clip_processor, device)
        embedding2 = get_image_embedding(frame2_path, clip_model, clip_processor, device)

        if embedding1 is None or embedding2 is None:
            print(f"Could not get embeddings. Appending {clip2_path} as a separate clip.")
            merged_clips.append(current_clip_group)
            current_clip_group = [clip2_path]
            continue

        # Calculate similarity
        similarity = torch.nn.functional.cosine_similarity(embedding1, embedding2).item()
        print(f"Similarity between {os.path.basename(clip1_path)} and {os.path.basename(clip2_path)}: {similarity:.4f}")

        if similarity > SIMILARITY_THRESHOLD:
            print("  -> Similar enough. Grouping for merge.")
            current_clip_group.append(clip2_path)
        else:
            print("  -> Not similar. Finalizing current group.")
            merged_clips.append(current_clip_group)
            current_clip_group = [clip2_path]

    merged_clips.append(current_clip_group)

    # Now, physically merge the grouped clips using ffmpeg
    final_clip_paths = []
    print("\nPerforming final merge operations...")
    for i, group in enumerate(merged_clips):
        output_path = os.path.join(temp_dir, f"final_clip_{i+1:03d}.mp4")
        if len(group) == 1:
            # Just copy the single clip
            shutil.copy(group[0], output_path)
        else:
            print(f"Merging {len(group)} clips into {os.path.basename(output_path)}...")
            # Create a file list for ffmpeg's concat demuxer
            file_list_path = os.path.join(temp_dir, "concat_list.txt")
            with open(file_list_path, 'w') as f:
                for clip_path in group:
                    f.write(f"file '{os.path.abspath(clip_path)}'\n")
            
            ffmpeg_cmd = [
                'ffmpeg', '-y', '-f', 'concat', '-safe', '0', 
                '-i', file_list_path, '-c', 'copy', output_path
            ]
            subprocess.run(ffmpeg_cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        final_clip_paths.append(output_path)
    
    print(f"Merging complete. Reduced {len(clip_paths)} clips to {len(final_clip_paths)}.")
    return final_clip_paths


def step_3_generate_captions(clip_paths, output_dir, device):
    """Generates captions for each video clip using a VLM."""
    print("\n--- Step 3: Generating captions ---")
    if not clip_paths:
        print("No clips to caption. Skipping.")
        return

    print("Loading captioning model (BLIP)...")
    caption_processor = BlipProcessor.from_pretrained(CAPTION_MODEL_ID)
    caption_model = BlipForConditionalGeneration.from_pretrained(CAPTION_MODEL_ID).to(device)

    for i, clip_path in enumerate(clip_paths):
        base_name = f"clip_{i+1:03d}"
        final_clip_path = os.path.join(output_dir, f"{base_name}.mp4")
        caption_path = os.path.join(output_dir, f"{base_name}.txt")
        frame_path = os.path.join(TEMP_DIR, "caption_frame.jpg")

        print(f"Processing {os.path.basename(clip_path)}...")
        
        # Move final clip to output directory
        shutil.move(clip_path, final_clip_path)

        # Extract frame for captioning
        if not extract_middle_frame(final_clip_path, frame_path):
            print(f"  -> Could not extract frame. Skipping caption.")
            continue
        
        # Generate caption
        try:
            raw_image = Image.open(frame_path).convert('RGB')
            inputs = caption_processor(raw_image, return_tensors="pt").to(device)
            with torch.no_grad():
                out = caption_model.generate(**inputs, max_new_tokens=50)
            caption = caption_processor.decode(out[0], skip_special_tokens=True)
            
            print(f"  -> Caption: {caption}")
            with open(caption_path, 'w') as f:
                f.write(caption)
        except Exception as e:
            print(f"  -> Failed to generate caption: {e}")


# --- MAIN EXECUTION ---

if __name__ == "__main__":
    # Setup directories
    if os.path.exists(OUTPUT_DIR):
        print(f"Output directory {OUTPUT_DIR} already exists. Please remove it or choose another.")
    else:
        os.makedirs(OUTPUT_DIR)

    if os.path.exists(TEMP_DIR):
        shutil.rmtree(TEMP_DIR)
    os.makedirs(TEMP_DIR)
    
    # Get device (CPU or GPU)
    processing_device = get_device()

    # --- Run Pipeline ---
    # Step 1: Split video into coarse scenes
    initial_clips = step_1_split_video_into_scenes(INPUT_VIDEO_PATH, TEMP_DIR)

    if initial_clips:
        # Step 2: Merge semantically similar clips
        final_clips_to_caption = step_2_merge_similar_clips(initial_clips, TEMP_DIR, processing_device)

        # Step 3: Generate captions for the final clips
        step_3_generate_captions(final_clips_to_caption, OUTPUT_DIR, processing_device)

        print("\n--- Pipeline Complete! ---")
        print(f"Final clips and captions are saved in the '{OUTPUT_DIR}' directory.")
    else:
        print("\n--- Pipeline Failed ---")
        print("Could not process the video.")

    # Cleanup
    if os.path.exists(TEMP_DIR):
        shutil.rmtree(TEMP_DIR)
    print("Temporary files cleaned up.")


