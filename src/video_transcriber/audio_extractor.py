from moviepy import VideoFileClip

def extract_audio(video_path, output_audio_path="video/temp_audio.wav"):
    clip = VideoFileClip(video_path)
    audio = clip.audio
    audio.write_audiofile(output_audio_path)
    clip.close()
