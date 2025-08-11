# Video Clipping & Captioning Pipeline

This project is a self-learning exercise to understand and implement a portion of the data processing pipeline described in the paper [**"Training Video Foundation Models with NVIDIA NeMo" (arXiv:2503.12964)**](https://arxiv.org/abs/2503.12964).

The Python code in this repository was generated with the assistance of **Google's Gemini**, serving as a code assistant to translate the concepts from the paper into a runnable script.

## Project Goal

The primary goal is to learn about the practical steps involved in preparing a large video dataset for training a foundation model as described in the aforementioned paper. This script **does not** train a model, but rather focuses on the pre-processing and annotation stage.

## The Pipeline

This script implements the "clipping pipeline" mentioned in the paper (section 2.1), which takes a raw video and turns it into a set of short, meaningful, and annotated clips.

The process involves three main steps:

1. **Scene Splitting:** The input video is first split into smaller clips wherever a significant scene change is detected. This is done using `PySceneDetect`.

2. **Semantic Merging:** To avoid overly short or fragmented clips, adjacent scenes are analyzed for semantic similarity using OpenAI's **CLIP model**. If two consecutive clips are very similar, they are merged back together.

3. **AI-Powered Captioning:** A descriptive caption is then generated for each final clip using Salesforce's **BLIP model**, a powerful Vision-Language Model (VLM). This creates the "synthetic captions" mentioned in the paper.

## How to Use

### Dependencies

This script relies on several open-source libraries. You can install them using pip:

```
pip install scenedetect[opencv] transformers torch Pillow ffmpeg-python
```

You also need to have **FFmpeg** installed on your system and available in your system's PATH. This is a critical dependency for the video manipulation steps.

### Running the Script

1. Place your input video in the same directory as the script and name it `input.mp4` (or change the `INPUT_VIDEO_PATH` variable in the script).

2. Run the script from your terminal:

   ```
   python video_pipeline.py
   ```

3. The final processed clips and their corresponding `.txt` caption files will be saved in the `final_clips` directory.

## Disclaimer

This is a simplified implementation created for learning purposes. The machine used is Apple MacBook Pro (Apple M3 Max, 48GB). It is not an official NVIDIA project and does not replicate the full scale, performance, or complexity of the NeMo framework. The models used (CLIP, BLIP) are open-source alternatives that run on consumer hardware, and the results will differ from the large-scale models used in the original paper.
