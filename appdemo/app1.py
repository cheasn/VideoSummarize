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


def process_video(video_file, progress=gr.Progress()):
    try:
        log = []
        # Step 1: 音频提取与转录
        progress(0.1, desc="提取音频...")
        audio_path = "video/temp_audio.wav"
        json_path = "video/transcriptions.json"
        extract_audio(video_file)
        transcribe_audio(audio_path, json_path)
        log.append("✅ 音频提取完成")
        torch.cuda.empty_cache()

        # Step 2: 关键帧提取
        progress(0.3, desc="提取关键帧...")
        extractor = DeepKeyframeExtractor(batch_size=16)
        result = extractor.extract_keyframes(video_file)
        log.append(f"🎯 提取到 {len(result['timestamps'])} 个关键帧")
        extractor.release()
        torch.cuda.empty_cache()

        # Step 3: 添加视觉标签
        progress(0.5, desc="分析视觉内容...")
        add_visual_labels("video/input_kf_features.pt", "video/output_data_with_labels.pt")
        torch.cuda.empty_cache()

        # Step 4: 对齐音频文本
        progress(0.6, desc="对齐音视频...")
        with open(json_path, "r", encoding="utf-8") as f:
            transcription = json.load(f)
        data = torch.load("video/output_data_with_labels.pt")
        aligned_texts = align_audio_to_keyframes(data["timestamps"], transcription, batch_size=1000)
        data["aligned_texts"] = aligned_texts
        torch.save(data, "video/input_kf_with_text.pt")
        log.append("📊 音视频对齐完成")
        torch.cuda.empty_cache()

        # Step 5: 生成描述
        progress(0.75, desc="生成描述...")
        generate_and_save_descriptions(
            labels=data["labels"],
            texts=data["aligned_texts"],
            output_path="video/descriptions.json",
            chunk_size=50
        )
        torch.cuda.empty_cache()

        # Step 6: 生成总结
        progress(0.9, desc="生成总结...")
        chunk_files = sorted(glob.glob("video/descriptions_chunk*.json"))
        summary = generate_summary_from_chunks(chunk_files)
        summary = re.sub(r"^(时间：\d{4}年).*?([，。])", r"\1\2", summary, flags=re.M)

        with open("video_summary.txt", "w", encoding="utf-8") as f:
            f.write(summary)

        return (
            summary,
            "\n".join(log),
            [
                "video/transcriptions.json",
                "video/input_kf_features.pt",
                "video_summary.txt"
            ]
        )

    except Exception as e:
        raise gr.Error(f"处理失败: {str(e)}")
    finally:
        torch.cuda.empty_cache()

# 界面布局
with gr.Blocks(title="视频分析系统", theme=gr.themes.Soft()) as demo:
    gr.Markdown("## 🎥 智能视频内容分析工作台")

    with gr.Row():
        # 输入面板
        with gr.Column(scale=1):
            video_input = gr.Video(label="上传视频文件", format="mp4")
            submit_btn = gr.Button("开始分析", variant="primary")

        # 输出面板
        with gr.Column(scale=2):
            with gr.Tabs():
                with gr.Tab("实时日志"):
                    log_output = gr.Textbox(label="处理日志", interactive=False, lines=15)

                with gr.Tab("生成总结"):
                    summary_output = gr.Markdown(label="视频总结")
                    download_btn = gr.DownloadButton(label="下载总结文件")

                with gr.Tab("中间结果"):
                    file_download = gr.File(label="可下载文件")

    # 事件绑定
    submit_btn.click(
        fn=process_video,
        inputs=[video_input],
        outputs=[summary_output, log_output, file_download],
        api_name="analyze_video"
    )

if __name__ == "__main__":
    os.environ["GRADIO_TEMP_DIR"] = "temp"
    demo.launch(server_port=7861, show_error=True)