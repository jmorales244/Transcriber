import os
import re
import time
import queue
import csv
import wave

import numpy as np
import sounddevice as sd
from unidecode import unidecode
from faster_whisper import WhisperModel

# ================= CONFIG =================
CSV_PATH = "Master_Glossary_UPDATED.csv"    # your CSV file in this folder
MODEL_SIZE = "small"                        # "tiny" is faster, "small" is a good balance
LISTEN_MAX_SECONDS = 15.0                   # How long we allow recording maximum (safety upper bound)
SILENCE_TIMEOUT = 2.5                       # How long silence must last before we auto-stop (seconds)
SILENCE_THRESHOLD = 0.01                    # Rough volume threshold to consider "not silent"
SAMPLE_RATE = 16000
CHANNELS = 1
# =========================================


# Words that should NOT become standalone glossary triggers
STOPWORDS = {
    "to", "be", "am", "is", "are", "the", "a", "an", "and", "or", "of", "for", "on", "in",
    "la", "el", "los", "las", "de", "y", "o", "que", "se"
}


def normalize_text(text: str) -> str:
    text = text.lower()
    text = unidecode(text)  # remove accents
    text = re.sub(r"[^a-z0-9\s]", " ", text)  # allow letters, numbers, spaces
    text = re.sub(r"\s+", " ", text).strip()
    return text


def process_term_variants(raw: str):
    """
    Turn a raw glossary term string into a list of normalized variants.
    Handles:
      - trailing ', to' (e.g., 'breastfeed, to' -> 'breastfeed')
      - parentheses (e.g., 'MRI (Magnetic Resonance Imaging)' -> 'mri', 'magnetic resonance imaging')
      - commas / semicolons / slashes as synonym separators
      - drops very short or stopword-only terms like 'to', 'a', 'el', etc.
      - expands multi-word medical terms ('magnetic resonance imaging' -> 'magnetic resonance')
    """
    raw = (raw or "").strip()
    if not raw:
        return []

    # ----------------------------------------------------------
    # 1) Strip trailing ", to"
    # ----------------------------------------------------------
    m = re.match(r"(.+),\s*to$", raw, flags=re.IGNORECASE)
    if m:
        raw_main = m.group(1).strip()
    else:
        raw_main = raw

    parts = []

    # ----------------------------------------------------------
    # 2) Extract content inside parentheses as separate variants
    #    e.g. "MRI (Magnetic Resonance Imaging)" ->
    #         ["MRI", "Magnetic Resonance Imaging"]
    # ----------------------------------------------------------
    if "(" in raw_main and ")" in raw_main:
        before, rest = raw_main.split("(", 1)
        inside, *_ = rest.split(")", 1)

        if before.strip():
            parts.append(before.strip())
        if inside.strip():
            parts.append(inside.strip())
    else:
        parts.append(raw_main)

    variants = set()

    # ----------------------------------------------------------
    # 3) Split synonyms on commas, semicolons, slashes, or "or"/"y"
    # ----------------------------------------------------------
    for p in parts:
        p2 = p.replace(" or ", ",").replace(" y ", ",")
        for piece in re.split(r"[;,/]", p2):
            piece = piece.strip()
            if not piece:
                continue

            norm = normalize_text(piece)
            if not norm:
                continue
            if len(norm) < 3:            # too short to matter
                continue
            if norm in STOPWORDS:        # drop junk words
                continue

            variants.add(norm)

    # ----------------------------------------------------------
    # 4) Expand multi-word terms
    #    If a term has EXACTLY 3 words (like "magnetic resonance imaging"),
    #    also add the first 2 words ("magnetic resonance")
    # ----------------------------------------------------------
    extra = set()
    for v in list(variants):
        words = v.split()
        if len(words) == 3:
            short = " ".join(words[:2])  # first two words
            if short not in STOPWORDS and len(short) >= 5:
                extra.add(short)
    variants |= extra

    return sorted(variants)



def load_glossary_from_csv(path: str):
    entries = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)

        # Handle BOM in 'English Terms' header
        fieldnames = reader.fieldnames or []
        english_key = None
        for h in fieldnames:
            if "English" in h:
                english_key = h
                break

        if english_key is None:
            raise RuntimeError(f"Could not find an English column in CSV headers: {fieldnames}")

        for row in reader:
            eng_raw = (row.get(english_key) or "").strip()
            spa_raw = (row.get("Spanish Terms") or "").strip().lstrip("\xa0")

            if not eng_raw and not spa_raw:
                continue

            eng_variants = process_term_variants(eng_raw)
            spa_variants = process_term_variants(spa_raw)

            entries.append(
                {
                    "eng_raw": eng_raw,
                    "spa_raw": spa_raw,
                    "eng_variants": eng_variants,
                    "spa_variants": spa_variants,
                }
            )

    return entries



def detect_language(text: str) -> str:
    t = text.lower()
    if any(c in t for c in "áéíóúñ") or any(
        w in t
        for w in [" el ", " la ", " los ", " las ", " que ", " usted", " ustedes"]
    ):
        return "es"
    return "en"


def find_matches(entries, transcript: str, lang: str):
    norm_text = normalize_text(transcript)
    matches = []

    for e in entries:
        variants = e["eng_variants"] if lang == "en" else e["spa_variants"]

        for v in variants:
            if not v:
                continue

            # Exact whole-word match
            base_pattern = r"\b" + re.escape(v) + r"\b"
            if re.search(base_pattern, norm_text):
                matches.append(e)
                break

            # Simple English inflections: sprain -> sprained / sprains / spraining
            if len(v) >= 4:
                inflect_pattern = r"\b" + re.escape(v) + r"(ed|ing|s)\b"
                if re.search(inflect_pattern, norm_text):
                    matches.append(e)
                    break

    return matches




def record_audio():
    """
    Record until:
      - we detect ≥ SILENCE_TIMEOUT seconds of silence after having heard speech, OR
      - we reach LISTEN_MAX_SECONDS.

    Returns:
      - numpy array of audio samples, or
      - None if no audio was captured.
    """
    print(f"\n🎙️ Listening... Speak now. (auto-stop after {SILENCE_TIMEOUT}s of silence)")
    q = queue.Queue()

    def callback(indata, frames, time_info, status):
        if status:
            print(status)
        try:
            q.put_nowait(indata.copy())
        except queue.Full:
            pass

    frames = []
    last_voice_time = None
    start_time = time.time()

    with sd.InputStream(samplerate=SAMPLE_RATE, channels=CHANNELS, callback=callback):
        while True:
            now = time.time()

            # Hard stop if we've been listening too long
            if now - start_time > LISTEN_MAX_SECONDS:
                print("⏹️ Max listen time reached.")
                break

            try:
                chunk = q.get(timeout=0.3)
            except queue.Empty:
                # No new audio chunk in 0.3s – check if we've already had voice + enough silence
                if last_voice_time is not None and (now - last_voice_time) >= SILENCE_TIMEOUT:
                    print("⏹️ Stopping due to silence.")
                    break
                continue

            frames.append(chunk)

            # Simple volume-based voice activity detection
            # Compute RMS of the chunk
            data = chunk.astype(np.float32)
            level = float(np.sqrt(np.mean(data**2)))  # root-mean-square volume

            if level > SILENCE_THRESHOLD:
                # We've heard something non-silent
                last_voice_time = now

            # If we've never heard anything, keep waiting for first speech,
            # ignoring ambient noise that stays below threshold.

    if not frames:
        print("⚠️ No audio captured (mic issue or silence). Try again.\n")
        return None

    audio = np.concatenate(frames, axis=0).flatten()
    print("⏹️ Done.")
    return audio




def save_temp_wav(audio, path="temp_input.wav"):
    with wave.open(path, "wb") as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(2)  # 16-bit
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(np.int16(audio * 32767).tobytes())
    return path


def main():
    if not os.path.exists(CSV_PATH):
        print(f"❌ CSV not found: {CSV_PATH}")
        return

    print("📚 Loading glossary from CSV...")
    entries = load_glossary_from_csv(CSV_PATH)
    print(f"✅ Loaded {len(entries)} terms.")

    print("🧠 Loading faster-whisper model...")
    model = WhisperModel(MODEL_SIZE, device="cpu")  # change to "cuda" if you have GPU
    print("✅ Model ready.\n")

    print("=== GLOSSARY LISTENER (OFFLINE) ===")
    print("Press ENTER to record; speak a sentence with a glossary term.")
    print("Type 'q' + ENTER to quit.\n")

    while True:
        cmd = input("Press ENTER to start, or 'q' to quit: ").strip().lower()
        if cmd == "q":
            print("👋 Bye, good luck studying!")
            break

        audio = record_audio()
        if audio is None:
            continue
        wav_path = save_temp_wav(audio)

        try:
            segments, info = model.transcribe(wav_path, beam_size=1, language=None)
            text = " ".join(seg.text for seg in segments).strip()
        finally:
            if os.path.exists(wav_path):
                os.remove(wav_path)

        if not text:
            print("⚠️ Nothing recognized, try again.\n")
            continue

        lang = detect_language(text)
        print(f"\n📝 Transcript ({'English' if lang=='en' else 'Spanish'}): {text}")

        matches = find_matches(entries, text, lang)

        if not matches:
            print("⚠️ No glossary terms detected.\n")
            continue

        print("\n📚 MATCHES:")
        print("--------------------------------")
        for m in matches:
            print("English:", m["eng_raw"])
            print("Spanish:", m["spa_raw"])
            print("--------------------------------")
        print()


if __name__ == "__main__":
    main()
