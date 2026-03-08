import gradio as gr
import torch
import json
import glob
import re
import os
from src.video_transcriber.audio_extractor import extract_audio
from src.video_transcriber.transcription import transcribe_audio
from src.video_processor.KeyframeExtractor import DeepKeyframeExtractor
from src.video_processor.LabelGenerator import add_visual_labels
from src.video_transcriber.align_audio import align_audio_to_keyframes
from src.summarize.generate_summarize import generate_and_save_descriptions
from src.summarize.generate_summarize import generate_summary_from_chunks
from src.summarize.generate_video import generate_summary_video  # Import the video summary function

def process_video(video_file, progress=gr.Progress()):
    try:
        log = []
        # Step 1: Audio extraction and transcription
        progress(0.1, desc="Extracting audio...")
        audio_path = "video/temp_audio.wav"
        json_path = "video/transcriptions.json"
        extract_audio(video_file)
        transcribe_audio(audio_path, json_path)
        log.append("✅ Audio extraction completed")
        torch.cuda.empty_cache()

        # Step 2: Keyframe extraction
        progress(0.3, desc="Extracting keyframes...")
        extractor = DeepKeyframeExtractor(batch_size=16)
        result = extractor.extract_keyframes(video_file)
        log.append(f"🎯 Extracted {len(result['timestamps'])} keyframes")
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
        summary_video_path = "video/output_summary.mp4"
        generate_summary_video(
            input_path=video_file,
            keyframe_path="video/input_kf_features.pt",
            output_path=summary_video_path,
            clip_duration=3.0
        )
        log.append("🎥 Video summary generated")
        torch.cuda.empty_cache()

        return (
            summary,
            "\n".join(log),
            [
                "video/transcriptions.json",
                "video/input_kf_features.pt",
                "video_summary.txt",
                summary_video_path
            ],
            summary_video_path  # Return video summary path for display
        )

    except Exception as e:
        raise gr.Error(f"Processing failed: {str(e)}")
    finally:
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

                with gr.Tab("Video Summary"):  # New tab for video summary
                    video_summary_output = gr.Video(label="Video Summary")  # Display video summary

    # Event binding
    submit_btn.click(
        fn=process_video,
        inputs=[video_input],
        outputs=[summary_output, log_output, file_download, video_summary_output],  # Add video summary output
        api_name="analyze_video"
    )

if __name__ == "__main__":
    os.environ["GRADIO_TEMP_DIR"] = "temp"
    demo.launch(server_port=7861, show_error=True)