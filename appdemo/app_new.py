import torch
import json
import re
import glob
import gradio as gr
from src.video_transcriber.audio_extractor import extract_audio
from src.video_transcriber.transcription import transcribe_audio
from src.video_processor.KeyframeExtractor import DeepKeyframeExtractor
from src.video_processor.LabelGenerator import add_visual_labels
from src.video_transcriber.align_audio import align_audio_to_keyframes
from src.summarize.generate_summarize import generate_and_save_descriptions
from src.summarize.generate_summarize import generate_summary_from_chunks

def main():
    # step1:extract audio from video and transcribe it into json
    video_path = "video/input.mp4"
    json_path = "video/transcriptions.json"
    audio_path = "video/temp_audio.wav"
    extract_audio(video_path)
    transcribe_audio(audio_path, json_path)
    torch.cuda.empty_cache()

    # step2: extract keyframes from video and save them into pt file
    extractor = DeepKeyframeExtractor(batch_size=16)
    result = extractor.extract_keyframes("video/input.mp4")
    print(f"提取到 {len(result['timestamps'])} 个关键帧")
    extractor.release()
    torch.cuda.empty_cache()

    # step3: add visial labels to keyframes and save them into pt file
    add_visual_labels("video/input_kf_features.pt", "video/output_data_with_labels.pt")
    torch.cuda.empty_cache()

    # step4: align audio to keyframes and save them into pt file
    with open("video/transcriptions.json", "r", encoding="utf-8") as f:
        transcription = json.load(f)
    data = torch.load("video/output_data_with_labels.pt")
    batch_size = 1000  # GTX1660Ti 6GB
    aligned_texts = align_audio_to_keyframes(data["timestamps"], transcription, batch_size=batch_size)
    data["aligned_texts"] = aligned_texts
    torch.save(data, "video/input_kf_with_text.pt")
    print("对齐文本已保存至: video/input_kf_with_text.pt")
    torch.cuda.empty_cache()

    # step5: generate descriptions and save them into json file to save GPU memory
    data = torch.load("video/input_kf_with_text.pt")
    generate_and_save_descriptions(
        labels=data["labels"],
        texts=data["aligned_texts"],
        output_path="video/descriptions.json",
        chunk_size=50  # 每50个描述存为一个文件
    )
    torch.cuda.empty_cache()

    #step6: generate summary and save it into json file
    chunk_files = sorted(glob.glob("video/descriptions_chunk*.json"))
    try:
        summary = generate_summary_from_chunks(chunk_files)
        summary = summary.replace("</think>", "").replace("<think>", "")
        summary = re.sub(r"^(时间：\d{4}年).*?([，。])", r"\1\2", summary, flags=re.M)
        with open("video_summary.txt", "w", encoding="utf-8") as f:
            f.write(summary)
            print("生成完成，已保存至 video_summary.txt")
            torch.cuda.empty_cache()
    except Exception as e:
        torch.cuda.empty_cache()
        print(f"生成失败: {str(e)}")
        raise
    torch.cuda.empty_cache()
    return summary

if __name__ == "__main__":
    main()