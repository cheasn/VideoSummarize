from moviepy import VideoFileClip, concatenate_videoclips
import torch
import numpy as np
import os

def merge_intervals(intervals):
    """合并重叠时间区间"""
    if not intervals:
        return []
    sorted_intervals = sorted(intervals, key=lambda x: x[0])
    merged = [sorted_intervals[0]]
    for current in sorted_intervals[1:]:
        last = merged[-1]
        if current[0] <= last[1]:
            merged[-1] = (last[0], max(last[1], current[1]))
        else:
            merged.append(current)
    return merged

def generate_summary_video(input_path, keyframe_path, output_path, clip_duration=3.0):
    """生成带音频的视频摘要 (兼容MoviePy 2.1.1)"""
    try:
        # 加载关键帧数据
        keyframe_data = torch.load(keyframe_path)
        timestamps = keyframe_data['timestamps']
        print(f"已加载 {len(timestamps)} 个关键帧")

        # 加载原始视频
        main_clip = VideoFileClip(input_path)
        print(f"视频信息: {main_clip.size} | 时长: {main_clip.duration:.2f}s | FPS: {main_clip.fps}")

        # 生成时间区间
        intervals = [
            (max(ts - clip_duration/2, 0), 
             min(ts + clip_duration/2, main_clip.duration))
            for ts in timestamps
        ]
        merged_intervals = merge_intervals(intervals)
        print(f"合并得到 {len(merged_intervals)} 个片段区间")

        # 生成子片段
        subclips = []
        for idx, (start, end) in enumerate(merged_intervals):
            try:
                # 直接截取包含音频的视频片段
                subclip = main_clip.subclipped(start, end)
                subclips.append(subclip)
                print(f"成功创建片段 {idx} ({start:.2f}-{end:.2f}s)")
            except Exception as e:
                print(f"片段 {idx} 创建失败: {str(e)}")
                continue

        if not subclips:
            raise ValueError("无有效视频片段")

        # 合并所有片段
        final_clip = concatenate_videoclips(subclips)
        
        # 输出视频文件
        final_clip.write_videofile(
            output_path,
            codec="libx264",
            audio_codec="aac",
            fps=main_clip.fps,
            threads=4,  # 启用多线程加速
        )
        print(f"视频已保存至: {os.path.abspath(output_path)}")

    except Exception as e:
        print(f"处理失败: {str(e)}")
        raise
    finally:
        # 资源清理
        if 'main_clip' in locals():
            main_clip.close()
        if 'subclips' in locals():
            for clip in subclips:
                clip.close()
        if 'final_clip' in locals():
            final_clip.close()
        torch.cuda.empty_cache()
        print("资源清理完成")