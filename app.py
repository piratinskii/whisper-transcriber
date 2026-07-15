import streamlit as st
import whisper
import tempfile
import os
import subprocess
import time
import torch
from pathlib import Path

st.set_page_config(
    page_title="Whisper Transcriber",
    page_icon="🎙️",
    layout="wide",
)

MODELS = {
    "tiny": {"label": "Tiny (~1 GB RAM, fastest, lowest quality)", "size": "tiny"},
    "base": {"label": "Base (~1 GB RAM, fast, decent quality)", "size": "base"},
    "small": {"label": "Small (~2 GB RAM, balanced)", "size": "small"},
    "medium": {"label": "Medium (~5 GB RAM, good quality)", "size": "medium"},
    "large": {"label": "Large (~10 GB RAM, best quality, slowest)", "size": "large"},
}

TRANSLATE_OPTIONS = {
    "none": "No translation",
    "english": "English",
    "russian": "Russian",
}


def get_device():
    if torch.backends.mps.is_available():
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def clear_forward_hooks(module: torch.nn.Module) -> None:
    module._forward_hooks.clear()
    module._forward_pre_hooks.clear()
    for child in module.children():
        clear_forward_hooks(child)


@st.cache_resource(show_spinner=False)
def load_model(model_name: str):
    device = get_device()
    return whisper.load_model(model_name, device=device)


def extract_audio(video_path: str, output_path: str) -> bool:
    try:
        subprocess.run(
            [
                "ffmpeg", "-y", "-i", video_path,
                "-vn", "-acodec", "pcm_s16le",
                "-ar", "16000", "-ac", "1",
                output_path,
            ],
            capture_output=True,
            check=True,
        )
        return True
    except subprocess.CalledProcessError:
        return False


def download_from_url(url: str, output_dir: str) -> str | None:
    try:
        output_template = os.path.join(output_dir, "downloaded.%(ext)s")
        result = subprocess.run(
            [
                "yt-dlp",
                "--no-playlist",
                "-f", "bestaudio[ext=m4a]/bestaudio/best",
                "-o", output_template,
                "--print", "filename",
                url,
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        filename = result.stdout.strip().split("\n")[-1]
        if os.path.exists(filename):
            return filename
        for f in os.listdir(output_dir):
            if f.startswith("downloaded"):
                return os.path.join(output_dir, f)
        return None
    except subprocess.CalledProcessError as e:
        st.error(f"Download failed: {e.stderr}")
        return None


def translate_text(text: str, target_lang: str) -> str:
    try:
        from deep_translator import GoogleTranslator
        chunks = []
        words = text.split()
        current_chunk = []
        current_len = 0

        for word in words:
            if current_len + len(word) + 1 > 4500:
                chunks.append(" ".join(current_chunk))
                current_chunk = [word]
                current_len = len(word)
            else:
                current_chunk.append(word)
                current_len += len(word) + 1

        if current_chunk:
            chunks.append(" ".join(current_chunk))

        translated_parts = []
        for chunk in chunks:
            translated = GoogleTranslator(source="he", target=target_lang).translate(chunk)
            translated_parts.append(translated)

        return " ".join(translated_parts)
    except Exception as e:
        return f"[Translation error: {e}]\n\n{text}"


def format_timestamp(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    if h > 0:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m}:{s:02d}"


def format_segments(segments) -> str:
    lines = []
    for seg in segments:
        start = format_timestamp(seg["start"])
        end = format_timestamp(seg["end"])
        lines.append(f"[{start} → {end}]  {seg['text'].strip()}")
    return "\n".join(lines)


# ── UI ──

st.markdown(
    """
    <style>
    .main-title {
        font-size: 2.5rem;
        font-weight: 700;
        margin-bottom: 0;
    }
    .subtitle {
        color: #888;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }
    .stTextArea textarea {
        font-family: 'SF Mono', 'Fira Code', 'Consolas', monospace;
        font-size: 0.9rem;
        line-height: 1.6;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<p class="main-title">Whisper Transcriber</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="subtitle">Hebrew video/audio → text transcription with timestamps</p>',
    unsafe_allow_html=True,
)

col_settings, col_input = st.columns([1, 2])

with col_settings:
    st.subheader("Settings")

    model_name = st.selectbox(
        "Model",
        options=list(MODELS.keys()),
        format_func=lambda k: MODELS[k]["label"],
        index=2,
    )

    translate_to = st.selectbox(
        "Translation",
        options=list(TRANSLATE_OPTIONS.keys()),
        format_func=lambda k: TRANSLATE_OPTIONS[k],
        index=0,
    )

    include_timestamps = st.checkbox("Include timestamps", value=True)

    device_info = get_device()
    st.caption(f"Device: **{device_info}** | ffmpeg: ✅ | yt-dlp: ✅")

with col_input:
    st.subheader("Input")

    input_mode = st.radio(
        "Source",
        ["Upload file", "Paste URL"],
        horizontal=True,
    )

    uploaded_file = None
    url_input = None

    if input_mode == "Upload file":
        uploaded_file = st.file_uploader(
            "Upload video or audio",
            type=["mp4", "mkv", "avi", "mov", "webm", "mp3", "wav", "m4a", "ogg", "flac"],
        )
    else:
        url_input = st.text_input(
            "Video/audio URL",
            placeholder="https://youtube.com/watch?v=... or direct link to file",
        )

start_btn = st.button("🎬 Start Transcription", type="primary", use_container_width=True)

if start_btn:
    if not uploaded_file and not url_input:
        st.warning("Please upload a file or paste a URL.")
        st.stop()

    with tempfile.TemporaryDirectory() as tmpdir:
        progress = st.progress(0, text="Preparing...")
        status = st.status("Working...", expanded=True)

        audio_path = os.path.join(tmpdir, "audio.wav")

        if url_input:
            status.write("⬇️ Downloading from URL...")
            progress.progress(5, text="Downloading...")
            downloaded = download_from_url(url_input, tmpdir)
            if not downloaded:
                st.error("Failed to download the file.")
                st.stop()
            status.write(f"✅ Downloaded: {os.path.basename(downloaded)}")
            progress.progress(20, text="Extracting audio...")
            status.write("🎵 Extracting audio...")
            if not extract_audio(downloaded, audio_path):
                audio_path = downloaded
            status.write("✅ Audio ready")
        else:
            progress.progress(5, text="Saving uploaded file...")
            status.write("💾 Saving uploaded file...")
            ext = Path(uploaded_file.name).suffix
            input_path = os.path.join(tmpdir, f"input{ext}")
            with open(input_path, "wb") as f:
                f.write(uploaded_file.getbuffer())

            progress.progress(15, text="Extracting audio...")
            status.write("🎵 Extracting audio...")

            audio_extensions = {".mp3", ".wav", ".m4a", ".ogg", ".flac"}
            if ext.lower() in audio_extensions:
                if ext.lower() == ".wav":
                    audio_path = input_path
                else:
                    if not extract_audio(input_path, audio_path):
                        audio_path = input_path
            else:
                if not extract_audio(input_path, audio_path):
                    st.error("Failed to extract audio. Is ffmpeg installed?")
                    st.stop()

            status.write("✅ Audio ready")

        progress.progress(30, text=f"Loading model '{model_name}'...")
        status.write(f"🧠 Loading Whisper model: **{model_name}**...")
        t0 = time.time()
        model = load_model(model_name)
        load_time = time.time() - t0
        status.write(f"✅ Model loaded in {load_time:.1f}s")

        progress.progress(50, text="Transcribing (this may take a while)...")
        status.write("📝 Transcribing audio in Hebrew...")
        t0 = time.time()

        clear_forward_hooks(model.decoder)
        try:
            result = model.transcribe(
                audio_path,
                language="he",
                task="transcribe",
                verbose=False,
                fp16=False,
            )
        finally:
            clear_forward_hooks(model.decoder)

        transcribe_time = time.time() - t0
        status.write(f"✅ Transcription done in {transcribe_time:.1f}s")
        progress.progress(85, text="Finalizing...")

        if include_timestamps:
            hebrew_text = format_segments(result["segments"])
        else:
            hebrew_text = result["text"].strip()

        translated_text = None
        if translate_to != "none":
            progress.progress(90, text=f"Translating to {TRANSLATE_OPTIONS[translate_to]}...")
            status.write(f"🌐 Translating to {TRANSLATE_OPTIONS[translate_to]}...")

            plain_text = result["text"].strip()
            lang_code = "en" if translate_to == "english" else "ru"
            translated_text = translate_text(plain_text, lang_code)
            status.write("✅ Translation done")

        progress.progress(100, text="Done!")
        status.update(label="✅ Complete!", state="complete")

    st.divider()

    st.subheader("📝 Hebrew Transcription")
    st.text_area(
        "Hebrew text",
        value=hebrew_text,
        height=400,
        label_visibility="collapsed",
    )

    col_dl1, col_dl2 = st.columns(2)
    with col_dl1:
        st.download_button(
            "⬇️ Download Hebrew (.txt)",
            data=hebrew_text,
            file_name="transcription_hebrew.txt",
            mime="text/plain",
            use_container_width=True,
        )
    with col_dl2:
        st.download_button(
            "⬇️ Download Hebrew (.md)",
            data=f"# Hebrew Transcription\n\n{hebrew_text}",
            file_name="transcription_hebrew.md",
            mime="text/markdown",
            use_container_width=True,
        )

    if translated_text:
        lang_label = TRANSLATE_OPTIONS[translate_to]
        st.subheader(f"🌐 {lang_label} Translation")
        st.text_area(
            f"{lang_label} text",
            value=translated_text,
            height=300,
            label_visibility="collapsed",
        )
        st.download_button(
            f"⬇️ Download {lang_label} (.txt)",
            data=translated_text,
            file_name=f"translation_{translate_to}.txt",
            mime="text/plain",
            use_container_width=True,
        )

    total_time = (load_time + transcribe_time)
    st.caption(
        f"Model: {model_name} | Device: {device_info} | "
        f"Load: {load_time:.1f}s | Transcribe: {transcribe_time:.1f}s | "
        f"Total: {total_time:.1f}s"
    )
