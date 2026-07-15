import os
import subprocess
import sys
import time
import torch
import whisper

OUTPUT_DIR = "/Users/evgeniip/Wix/Work utils/whisper-transcriber"
DEFAULT_VIDEO = (
    "/Users/evgeniip/Wix/Work utils/whisper-transcriber/"
    "Intake forms_ QA Kickoff - 2026_06_30 15_47 IDT - Recording.mp4"
)


def format_timestamp(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    if h > 0:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m}:{s:02d}"


def clear_forward_hooks(module: torch.nn.Module) -> None:
    module._forward_hooks.clear()
    module._forward_pre_hooks.clear()
    for child in module.children():
        clear_forward_hooks(child)


def main():
    video = DEFAULT_VIDEO
    model_name = "large"
    for arg in sys.argv[1:]:
        if arg in ("tiny", "base", "small", "medium", "large"):
            model_name = arg
        elif os.path.isfile(arg):
            video = arg

    stem = os.path.splitext(os.path.basename(video))[0]
    audio_path = os.path.join(OUTPUT_DIR, "_temp_audio.wav")
    txt_out = os.path.join(OUTPUT_DIR, f"{stem}.txt")
    md_out = os.path.join(OUTPUT_DIR, f"{stem}.md")

    print(f"Video: {video}")
    print(f"Model: {model_name}")

    print("Extracting audio...")
    t0 = time.time()
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", video,
            "-vn", "-acodec", "pcm_s16le",
            "-ar", "16000", "-ac", "1",
            audio_path,
        ],
        check=True,
        capture_output=True,
    )
    print(f"Audio extracted in {time.time() - t0:.1f}s")

    print(f"Loading Whisper model '{model_name}'...")
    t0 = time.time()
    model = whisper.load_model(model_name, device="cpu")
    print(f"Model loaded in {time.time() - t0:.1f}s")

    print("Transcribing (Hebrew)...")
    t0 = time.time()
    clear_forward_hooks(model.decoder)
    try:
        result = model.transcribe(
            audio_path,
            language="he",
            task="transcribe",
            verbose=True,
            fp16=False,
        )
    finally:
        clear_forward_hooks(model.decoder)
    print(f"Transcription done in {time.time() - t0:.1f}s")

    lines = []
    for seg in result["segments"]:
        start = format_timestamp(seg["start"])
        end = format_timestamp(seg["end"])
        lines.append(f"[{start} → {end}]  {seg['text'].strip()}")
    text = "\n".join(lines)

    with open(txt_out, "w", encoding="utf-8") as f:
        f.write(text)
    with open(md_out, "w", encoding="utf-8") as f:
        f.write(f"# Hebrew Transcription\n\n{text}")

    if os.path.exists(audio_path):
        os.remove(audio_path)

    print(f"Saved: {txt_out}")
    print(f"Saved: {md_out}")


if __name__ == "__main__":
    main()
