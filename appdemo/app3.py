import gradio as gr
import torch
import json
import glob
import re
import os
import tempfile
import shutil
from src.video_transcriber.audio_extractor import extract_audio
from src.video_transcriber.transcription import transcribe_audio
from src.video_processor.KeyframeExtractor import DeepKeyframeExtractor
from src.video_processor.LabelGenerator import add_visual_labels
from src.video_transcriber.align_audio import align_audio_to_keyframes
from src.summarize.generate_summarize import generate_and_save_descriptions
from src.summarize.generate_summarize import generate_summary_from_chunks
from src.summarize.generate_video import generate_summary_video

def process_video(video_file, progress=gr.Progress()):
    try:
        log = []
        # Step 0: Handle video file input
        if isinstance(video_file, str):
            temp_video_path = video_file
        else:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as temp_video:
                temp_video.write(video_file.read())
                temp_video_path = temp_video.name
        log.append(f"📂 Using video path: {temp_video_path}")

        # Ensure output directory exists
        os.makedirs("video", exist_ok=True)

        # Step 1: Audio extraction and transcription
        progress(0.1, desc="Extracting audio...")
        audio_path = "video/temp_audio.wav"
        json_path = "video/transcriptions.json"
        extract_audio(temp_video_path)
        transcribe_audio(audio_path, json_path)
        log.append("✅ Audio extraction completed")
        torch.cuda.empty_cache()

        # Step 2: Keyframe extraction
        progress(0.3, desc="Extracting keyframes...")
        extractor = DeepKeyframeExtractor(batch_size=16)
        result = extractor.extract_keyframes(temp_video_path)
        log.append(f"🎯 Extracted {len(result['timestamps'])} keyframes: {result['timestamps']}")
        extractor.release()
        torch.cuda.empty_cache()

        # Step 3: Add visual labels
        progress(0.5, desc="Analyzing visual content...")
        add_visual_labels("video/input_kf_features.pt", "video/output_data_with_labels.pt")
        torch.cuda.empty_cache()

        # Step 4: Align audio text
        progress(0.6, desc="Aligning audio and video...")
        with open(json_path, "r", encoding="utf-8") as f:
            transcription = json.load(f)
        data = torch.load("video/output_data_with_labels.pt")
        aligned_texts = align_audio_to_keyframes(data["timestamps"], transcription, batch_size=1000)
        data["aligned_texts"] = aligned_texts
        torch.save(data, "video/input_kf_with_text.pt")
        log.append("📊 Audio-video alignment completed")
        torch.cuda.empty_cache()

        # Step 5: Generate descriptions
        progress(0.75, desc="Generating descriptions...")
        generate_and_save_descriptions(
            labels=data["labels"],
            texts=data["aligned_texts"],
            output_path="video/descriptions.json",
            chunk_size=50
        )
        torch.cuda.empty_cache()

        # Step 6: Generate summary
        progress(0.9, desc="Generating summary...")
        chunk_files = sorted(glob.glob("video/descriptions_chunk*.json"))
        summary = generate_summary_from_chunks(chunk_files)
        summary = re.sub(r"^(时间：\d{4}年).*?([，。])", r"\1\2", summary, flags=re.M)

        with open("video_summary.txt", "w", encoding="utf-8") as f:
            f.write(summary)
        log.append("📝 Text summary generated")

        # Step 7: Generate video summary
        progress(0.95, desc="Generating video summary...")
        summary_video_path = os.path.abspath("video/output_summary.mp4")
        generate_summary_video(
            input_path=temp_video_path,
            keyframe_path="video/input_kf_features.pt",
            output_path=summary_video_path,
            clip_duration=3.0
        )

        # Verify and prepare file for Gradio
        # if os.path.exists(summary_video_path) and os.path.getsize(summary_video_path) > 0:
        #     log.append(f"🎥 Video summary generated at {summary_video_path} (size: {os.path.getsize(summary_video_path)} bytes)")
        #     # Copy to Gradio temp directory
        #     gradio_temp_dir = os.environ.get("GRADIO_TEMP_DIR", "temp")
        #     gradio_temp_path = os.path.join(gradio_temp_dir, "output_summary.mp4")
        #     os.makedirs(os.path.dirname(gradio_temp_path), exist_ok=True)
        #     shutil.copy(summary_video_path, gradio_temp_path)
        #     log.append(f"📥 Copied to Gradio temp: {gradio_temp_path}")
        #     final_video_path = gradio_temp_path
        #     # Verify the copied file
        #     if not os.path.exists(gradio_temp_path) or os.path.getsize(gradio_temp_path) == 0:
        #         log.append(f"⚠️ Copied file invalid at {gradio_temp_path}, falling back to original")
        #         final_video_path = summary_video_path
        # else:
        #     log.append(f"❌ Video summary file invalid or not found at {summary_video_path}")
        #     final_video_path = None
        if os.path.exists(summary_video_path) and os.path.getsize(summary_video_path) > 0:
            log.append(f"🎥 Video summary generated at {summary_video_path}")
            final_video_path = summary_video_path
        else:
            log.append("❌ Video summary generation failed")
            final_video_path = None
        torch.cuda.empty_cache()

        return (
            summary,
            "\n".join(log),
            [
                "video/transcriptions.json",
                "video/input_kf_features.pt",
                "video_summary1.txt",
                "video/output_summary.mp4"
            ],
            final_video_path  # Return path directly for gr.Video
        )

    except Exception as e:
        raise gr.Error(f"Processing failed: {str(e)}")
    finally:
        if 'temp_video_path' in locals() and not isinstance(video_file, str):
            os.remove(temp_video_path)
        torch.cuda.empty_cache()

# Interface layout
with gr.Blocks(title="Video Analysis System", theme=gr.themes.Soft()) as demo:
    gr.Markdown("## 🎥 Intelligent Video Content Analysis Workstation")

    with gr.Row():
        # Input panel
        with gr.Column(scale=1):
            video_input = gr.Video(label="Upload Video File", format="mp4")
            submit_btn = gr.Button("Start Analysis", variant="primary")

        # Output panel
        with gr.Column(scale=2):
            with gr.Tabs():
                with gr.Tab("Live Log"):
                    log_output = gr.Textbox(label="Processing Log", interactive=False, lines=15)

                with gr.Tab("Generated Summary"):
                    summary_output = gr.Markdown(label="Video Summary")
                    download_btn = gr.DownloadButton(label="Download Summary File")

                with gr.Tab("Intermediate Results"):
                    file_download = gr.File(label="Downloadable Files")

                with gr.Tab("Video Summary"):
                    video_summary_output = gr.Video(label="Video Summary")

    # Event binding
    submit_btn.click(
        fn=process_video,
        inputs=[video_input],
        outputs=[summary_output, log_output, file_download, video_summary_output],
        api_name="analyze_video"
    )

if __name__ == "__main__":
    os.environ["GRADIO_TEMP_DIR"] = "temp"
    demo.launch(server_port=7861, show_error=True,allowed_paths=["video", "temp"], debug=True)