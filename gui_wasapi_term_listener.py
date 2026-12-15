import os
import re
import csv
import time
import queue
import threading
import wave

import sounddevice as sd
import numpy as np
import sounddevice as sd
import tkinter as tk
from tkinter import scrolledtext, ttk
from unidecode import unidecode
from faster_whisper import WhisperModel

# ===================== CONFIG ===========================
CSV_PATH = "Master_Glossary_UPDATED.csv"   # glossary file
MODEL_SIZE = "small"                       # "tiny", "small", etc.
SAMPLE_RATE = 16000

# Words that should NOT be standalone triggers
STOPWORDS = {
    "to", "be", "am", "is", "are", "the", "a", "an", "and", "or", "of", "for", "on", "in",
    "la", "el", "los", "las", "de", "y", "o", "que", "se", "en"
}
# ========================================================

# print(sd.query_hostapis())
def normalize_text(text: str) -> str:
    text = text.lower()
    text = unidecode(text)  # remove accents
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def process_term_variants(raw: str):
    """
    Turn a raw glossary term string into a list of normalized variants.
    Handles:
      - trailing ', to' (e.g., 'breastfeed, to' -> 'breastfeed')
      - parentheses (e.g., 'MRI (Magnetic Resonance Imaging)' -> 'mri', 'magnetic resonance imaging')
      - commas / semicolons / slashes as synonym separators
      - drops very short or stopword-only terms
      - expands some 3-word phrases ('magnetic resonance imaging' -> 'magnetic resonance')
    """
    raw = (raw or "").strip()
    if not raw:
        return []

    # 1) Strip trailing ", to"
    m = re.match(r"(.+),\s*to$", raw, flags=re.IGNORECASE)
    if m:
        raw_main = m.group(1).strip()
    else:
        raw_main = raw

    parts = []

    # 2) Pull out parentheses: "MRI (Magnetic Resonance Imaging)"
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

    # 3) Split on commas / semicolons / slashes / "or" / "y"
    for p in parts:
        p2 = p.replace(" or ", ",").replace(" y ", ",")
        # split on comma too
        for piece in re.split(r"[;,/]", p2):
            piece = piece.strip()
            if not piece:
                continue
            norm = normalize_text(piece)
            if not norm:
                continue
            if len(norm) < 3:
                continue
            if norm in STOPWORDS:
                continue
            variants.add(norm)

    # 4) Expand some 3-word terms → first 2 words, but NOT if they start with a stopword
    extra = set()
    for v in list(variants):
        words = v.split()
        if len(words) == 3:
            if words[0] in STOPWORDS:
                # e.g. "en la carretera" -> do NOT create "en la"
                continue
            short = " ".join(words[:2])
            if short not in STOPWORDS and len(short) >= 5:
                extra.add(short)

    # 5) For things like 'ct scan' or 'cat scan', also add plain 'ct' / 'cat'
    for v in list(variants):
        words = v.split()
        if len(words) == 2 and words[1] == "scan":
            first = words[0]
            if 2 <= len(first) <= 4 and first.isalpha():
                extra.add(first)

    variants |= extra
    return sorted(variants)


def extract_acronyms(eng_raw: str):
    """
    Find all 2-5 letter ALL-CAPS acronyms in the English term.
    Examples:
      'Computerized Tomography (CT scan)' -> ['ct']
      'MRI (Magnetic Resonance Imaging)' -> ['mri']
      'Do Not Resuscitate (DNR)' -> ['dnr']
    """
    acronyms = set()
    for m in re.findall(r"\b([A-Z]{2,5})\b", eng_raw or ""):
        norm = normalize_text(m)
        if norm and norm not in STOPWORDS:
            acronyms.add(norm)
    return sorted(acronyms)


def load_glossary_from_csv(path: str):
    entries = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)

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
            acronyms = extract_acronyms(eng_raw)

            # Ensure acronyms are also variants for English matching
            for ac in acronyms:
                if ac not in eng_variants:
                    eng_variants.append(ac)

            entries.append(
                {
                    "eng_raw": eng_raw,
                    "spa_raw": spa_raw,
                    "eng_variants": eng_variants,
                    "spa_variants": spa_variants,
                    "acronyms": acronyms,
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


def detect_spelled_acronyms(norm_text: str):
    """
    Detect sequences like 'c t', 'c a t', 'm r i' in normalized text and
    return a dict {acronym -> first character index in the text}.
    """
    tokens = [
        (m.group(1), m.start())
        for m in re.finditer(r"\b([a-z0-9]+)\b", norm_text)
    ]

    found = {}
    n = len(tokens)
    i = 0

    while i < n:
        tok, start = tokens[i]
        if len(tok) == 1 and tok.isalpha():
            letters = [tok]
            first_pos = start
            j = i + 1

            # collect up to 4 single-letter tokens
            while (
                j < n
                and len(tokens[j][0]) == 1
                and tokens[j][0].isalpha()
                and len(letters) < 4
            ):
                letters.append(tokens[j][0])
                j += 1

            if 2 <= len(letters) <= 4:
                ac = "".join(letters)
                if ac not in found or first_pos < found[ac]:
                    found[ac] = first_pos

            i = j
        else:
            i += 1

    return found


def find_matches(entries, transcript: str, lang: str):
    norm_text = normalize_text(transcript)
    tokens = set(norm_text.split())
    spelled_acros_pos = detect_spelled_acronyms(norm_text)

    match_records = []  # list of (pos, csv_index, entry)

    for idx, e in enumerate(entries):
        variants = e["eng_variants"] if lang == "en" else e["spa_variants"]
        acronyms = e["acronyms"] if lang == "en" else []

        variants_sorted = sorted(
            variants,
            key=lambda v: (-len(v.split()), -len(v))
        )

        best_pos = None

        # 1) direct phrase / word matches + simple English inflections
        for v in variants_sorted:
            if not v:
                continue

            base_pattern = r"\b" + re.escape(v) + r"\b"
            m = re.search(base_pattern, norm_text)
            if m:
                best_pos = m.start()
                break

            if lang == "en" and len(v) >= 4 and " " not in v:
                inflect_pattern = r"\b" + re.escape(v) + r"(ed|ing|s)\b"
                m2 = re.search(inflect_pattern, norm_text)
                if m2:
                    best_pos = m2.start()
                    break

        # 2) acronyms (only for English), if nothing matched yet
        if best_pos is None and acronyms:
            for ac in acronyms:
                pos = None
                m = re.search(r"\b" + re.escape(ac) + r"\b", norm_text)
                if m:
                    pos = m.start()
                elif ac in spelled_acros_pos:
                    pos = spelled_acros_pos[ac]

                if pos is not None:
                    best_pos = pos
                    break

        if best_pos is not None:
            match_records.append((best_pos, idx, e))

    match_records.sort(key=lambda t: (t[0], t[1]))
    return [rec[2] for rec in match_records]


def save_temp_wav(audio_mono, path="temp_input_gui.wav"):
    """
    audio_mono: 1D float numpy array in [-1, 1]
    """
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)      # mono
        wf.setsampwidth(2)      # 16-bit
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(np.int16(audio_mono * 32767).tobytes())
    return path


class GlossaryGUI:
    def __init__(self, root, model, entries):
        self.root = root
        self.model = model
        self.entries = entries

        self.is_recording = False
        self.audio_frames = []
        self.audio_queue = queue.Queue()
        self.stream = None

        self.processing_time_sec = 0.0

        # input source selection
        self.input_source = tk.StringVar(value="Microphone")

        self._build_ui()

    def _build_ui(self):
        self.root.title("Glossary Listener (Push-to-Talk)")
        self.root.geometry("720x540")

        self.status_var = tk.StringVar(value="Ready")
        self.processing_var = tk.StringVar(value="Processing time: --")

        # Button
        self.listen_button = ttk.Button(self.root, text="HOLD TO LISTEN")
        self.listen_button.pack(pady=10, ipadx=10, ipady=10)

        # Bind press + release for push-to-talk behavior (mouse)
        self.listen_button.bind("<ButtonPress-1>", self.start_recording)
        self.listen_button.bind("<ButtonRelease-1>", self.stop_recording)

        # Bind SPACE as push-to-talk (keyboard hold)
        self.root.bind_all("<KeyPress-space>", self.start_recording)
        self.root.bind_all("<KeyRelease-space>", self.stop_recording)

        # Enter key: toggle on/off
        self.root.bind_all("<KeyPress-Return>", self.toggle_recording)

        # Status label
        status_label = ttk.Label(self.root, textvariable=self.status_var)
        status_label.pack(pady=2)

        # Timing label
        timing_frame = ttk.Frame(self.root)
        timing_frame.pack(pady=2)
        ttk.Label(timing_frame, textvariable=self.processing_var).grid(row=0, column=0, padx=10)

        # Input source dropdown
        source_frame = ttk.Frame(self.root)
        source_frame.pack(pady=4)

        ttk.Label(source_frame, text="Input source:").grid(row=0, column=0, padx=(10, 4))
        self.source_combo = ttk.Combobox(
            source_frame,
            textvariable=self.input_source,
            state="readonly",
            values=["Microphone", "System audio (loopback)"],
            width=28,
        )
        self.source_combo.grid(row=0, column=1, padx=4)
        self.source_combo.current(0)

        # Transcript box
        ttk.Label(self.root, text="Transcript:").pack(anchor="w", padx=10)
        self.transcript_box = scrolledtext.ScrolledText(self.root, height=5, wrap=tk.WORD)
        self.transcript_box.pack(fill="both", expand=False, padx=10, pady=5)

        # Matches box
        ttk.Label(self.root, text="Matches:").pack(anchor="w", padx=10)
        self.matches_box = scrolledtext.ScrolledText(self.root, height=12, wrap=tk.WORD)
        self.matches_box.pack(fill="both", expand=True, padx=10, pady=5)

    # ---------- Recording / audio ----------

    def toggle_recording(self, event=None):
        """
        Enter key: toggle recording on/off.
        If focus is inside a text widget, ignore (so Enter won't mess up typing).
        """
        widget = event.widget if event is not None else None
        if isinstance(widget, tk.Text):
            return

        if self.is_recording:
            self.stop_recording()
        else:
            self.start_recording()

    def start_recording(self, event=None):
        if self.is_recording:
            return

        self.is_recording = True
        self.audio_frames = []
        self.audio_queue = queue.Queue()
        self.status_var.set("Listening... (release / Enter to stop)")
        self.listen_button.config(text="LISTENING...")

        def callback(indata, frames, time_info, status):
            if status:
                print(status)
            try:
                self.audio_queue.put_nowait(indata.copy())
            except queue.Full:
                pass

        source = self.input_source.get()

        try:
            if source.startswith("System audio"):
                # ----- WASAPI loopback on default output device -----
                hostapis = sd.query_hostapis()
                wasapi_index = None
                for idx, ha in enumerate(hostapis):
                    if "wasapi" in (ha.get("name") or "").lower():
                        wasapi_index = idx
                        break

                if wasapi_index is None:
                    raise RuntimeError("WASAPI host API not found")

                default_out = hostapis[wasapi_index].get("default_output_device", -1)
                if default_out is None or default_out < 0:
                    raise RuntimeError("No default WASAPI output device")

                wasapi_settings = sd.WasapiSettings(loopback=True)

                self.stream = sd.InputStream(
                    samplerate=SAMPLE_RATE,
                    channels=2,   # stereo system audio
                    device=default_out,
                    dtype="float32",
                    callback=callback,
                    extra_settings=wasapi_settings,
                )
                self.status_var.set("Listening (system audio loopback).")

            else:
                # ----- Normal microphone -----
                self.stream = sd.InputStream(
                    samplerate=SAMPLE_RATE,
                    channels=1,
                    dtype="float32",
                    callback=callback,
                )
                self.status_var.set("Listening (microphone).")

            # IMPORTANT: actually start the stream
            self.stream.start()

        except Exception as e:
            # Fallback to microphone if loopback fails
            self.status_var.set(f"Loopback failed, using microphone instead: {e}")
            self.stream = sd.InputStream(
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype="float32",
                callback=callback,
            )
            self.stream.start()

        threading.Thread(target=self._collect_audio, daemon=True).start()


    def _collect_audio(self):
        while self.is_recording:
            try:
                chunk = self.audio_queue.get(timeout=0.1)
                self.audio_frames.append(chunk)
            except queue.Empty:
                continue

    def stop_recording(self, event=None):
        if not self.is_recording:
            return

        self.is_recording = False
        self.status_var.set("Processing audio...")
        self.listen_button.config(text="HOLD TO LISTEN")

        if self.stream is not None:
            try:
                self.stream.stop()
                self.stream.close()
            except Exception:
                pass
            self.stream = None

        if not self.audio_frames:
            self.status_var.set("No audio captured. Try again.")
            return

        # Concatenate and convert to mono
        audio = np.concatenate(self.audio_frames, axis=0)
        if audio.ndim == 2:
            audio_mono = audio.mean(axis=1)  # average L/R
        else:
            audio_mono = audio

        threading.Thread(target=self._process_audio, args=(audio_mono,), daemon=True).start()

    # ---------- Processing / matching ----------

    def _process_audio(self, audio_mono):
        try:
            t0 = time.time()

            wav_path = save_temp_wav(audio_mono)
            segments, info = self.model.transcribe(wav_path, beam_size=1, language=None)
            try:
                os.remove(wav_path)
            except OSError:
                pass

            text = " ".join(seg.text for seg in segments).strip()
            if not text:
                self.processing_time_sec = time.time() - t0
                self._update_ui("", "Nothing recognized.", [], self.processing_time_sec)
                return

            lang = detect_language(text)
            matches = find_matches(self.entries, text, lang)

            self.processing_time_sec = time.time() - t0

            lang_label = "English" if lang == "en" else "Spanish"
            status_text = f"Transcript language: {lang_label}"

            self._update_ui(text, status_text, matches, self.processing_time_sec)
        except Exception as e:
            self.processing_time_sec = 0.0
            self._update_ui("", f"Error: {e}", [], self.processing_time_sec)

    def _update_ui(self, transcript, status, matches, processing_time_sec):
        def update():
            self.status_var.set(status)
            self.processing_var.set(f"Processing time: {processing_time_sec:.2f} s")

            self.transcript_box.delete("1.0", tk.END)
            self.transcript_box.insert(tk.END, transcript)

            self.matches_box.delete("1.0", tk.END)
            if not matches:
                self.matches_box.insert(tk.END, "No glossary terms detected.\n")
            else:
                for m in matches:
                    self.matches_box.insert(tk.END, "English: " + m["eng_raw"] + "\n")
                    self.matches_box.insert(tk.END, "Spanish: " + m["spa_raw"] + "\n")
                    self.matches_box.insert(tk.END, "-" * 40 + "\n")

        self.root.after(0, update)


# ---------- main ----------

def main():
    if not os.path.exists(CSV_PATH):
        print(f"❌ CSV not found: {CSV_PATH}")
        return

    print("📚 Loading glossary from CSV.")
    entries = load_glossary_from_csv(CSV_PATH)
    print(f"✅ Loaded {len(entries)} terms.")

    print("🧠 Loading faster-whisper model...")
    model = WhisperModel(MODEL_SIZE, device="cpu")
    print("✅ Model ready. Launching GUI...")

    root = tk.Tk()
    app = GlossaryGUI(root, model, entries)
    root.mainloop()


if __name__ == "__main__":
    main()
