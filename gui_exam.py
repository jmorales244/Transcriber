import os
import re
import csv
import time
import queue
import threading
import wave
import random

import numpy as np
import sounddevice as sd
import tkinter as tk
from tkinter import scrolledtext, ttk
from unidecode import unidecode
from faster_whisper import WhisperModel

# ===================== CONFIG ===========================
CSV_PATH = "Master_Glossary_UPDATED.csv"   # your glossary CSV
MODEL_SIZE = "small"               # "tiny", "small", etc.
SAMPLE_RATE = 16000
CHANNELS = 1

# Words that should NOT be standalone triggers
STOPWORDS = {
    "to", "be", "am", "is", "are", "the", "a", "an", "and", "or", "of", "for", "on", "in",
    "la", "el", "los", "las", "de", "y", "o", "que", "se"
}
# ========================================================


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
      - drops very short or stopword-only terms like 'to', 'a', 'el', etc.
      - expands 3-word terms ('magnetic resonance imaging' -> also 'magnetic resonance')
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

    # 2) Pull out parentheses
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

    # 4) Expand 3-word terms → first 2 words
    extra = set()
    for v in list(variants):
        words = v.split()
        if len(words) == 3:
            short = " ".join(words[:2])
            if short not in STOPWORDS and len(short) >= 5:
                extra.add(short)
    variants |= extra

    return sorted(variants)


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

            # exact match
            base_pattern = r"\b" + re.escape(v) + r"\b"
            if re.search(base_pattern, norm_text):
                matches.append(e)
                break

            # simple English inflections: sprain -> sprained / sprains / spraining
            if lang == "en" and len(v) >= 4:
                inflect_pattern = r"\b" + re.escape(v) + r"(ed|ing|s)\b"
                if re.search(inflect_pattern, norm_text):
                    matches.append(e)
                    break

    return matches


def save_temp_wav(audio, path="temp_input_exam.wav"):
    with wave.open(path, "wb") as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(2)  # 16-bit
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(np.int16(audio * 32767).tobytes())
    return path


# ============ Conversation generator ======================

def extract_primary_english(eng_raw: str) -> str:
    s = (eng_raw or "").strip()
    if not s:
        return ""
    # remove trailing ", to"
    if s.lower().endswith(", to"):
        s = s[:-3]
    # pick first before comma
    s = s.split(",")[0].strip()
    # drop leading articles
    s = re.sub(r"^(the|a|an)\s+", "", s, flags=re.IGNORECASE)
    return s


def extract_primary_spanish(spa_raw: str) -> str:
    s = (spa_raw or "").strip()
    if not s:
        return ""
    # first synonym only
    s = s.split(",")[0].strip()
    # remove leading articles
    s = re.sub(r"^(el|la|los|las)\s+", "", s, flags=re.IGNORECASE)
    return s



DOCTOR_TEMPLATES_EN = [
    "I’m concerned about your problem with {term}. When did it start?",
    "Because of your issue with {term}, we need to run some tests.",
    "Has the problem with {term} gotten worse in the last few days?",
    "We think your {term} may be related to today’s visit.",
    "Your problem with {term} could be a sign of something more serious, so we must check it carefully.",
    "Because of the history of {term}, I’d like to order additional imaging.",
    "If your {term} gets worse, you must return to the emergency room.",
    "We will prescribe medication to help with your {term}.",
    "Your problem with {term} appears to be stable, but we’ll keep monitoring it.",
    "This issue with {term} may improve with rest and physical therapy."
]

PATIENT_TEMPLATES_ES = [
    "Tengo un problema con {term} desde hace varios días y cada vez empeora.",
    "Me preocupa mucho este problema con {term} porque no me deja dormir.",
    "El problema con {term} empeora cuando camino o cuando subo escaleras.",
    "A veces el problema con {term} desaparece, pero luego regresa de repente.",
    "Siento que el problema con {term} es más fuerte por las noches.",
    "Ya tomé medicina, pero el problema con {term} sigue igual.",
    "El problema con {term} empezó después del accidente de carro.",
    "Cuando respiro profundo, el problema con {term} aumenta.",
    "No puedo trabajar bien por este problema con {term}.",
    "Este problema con {term} me asusta porque nunca lo había tenido antes."
]



def generate_exam_conversation(entries, num_segments=40):
    """
    Build a list of segments like:
      {
        "speaker": "Doctor" / "Paciente",
        "src_lang": "en" / "es",
        "dst_lang": "es" / "en",
        "text": "line to interpret",
        "term_eng": ...,
        "term_spa": ...
      }

    Conversation is structured:
      - 1–8: chief complaint & basic history (focus on main term)
      - 9–16: more history / impact on daily life
      - 17–24: tests, imaging, lab work
      - 25–32: results & diagnosis
      - 33–40: treatment & follow-up / billing
    """
    usable = [e for e in entries if e["eng_raw"].strip() and e["spa_raw"].strip()]
    if not usable:
        return []

    random.shuffle(usable)
    base_terms = usable[:min(len(usable), 50)]

    # Choose a main complaint term for the scenario
    main_entry = random.choice(base_terms)
    main_eng = extract_primary_english(main_entry["eng_raw"])
    main_spa = extract_primary_spanish(main_entry["spa_raw"])

    # Helper to pick some other term from the pool
    def pick_other_term():
        e = random.choice(base_terms)
        return (
            extract_primary_english(e["eng_raw"]),
            extract_primary_spanish(e["spa_raw"]),
        )

    segments = []

    for i in range(num_segments):
        # Decide which "phase" we are in
        if i < 8:
            phase = "chief"
        elif i < 16:
            phase = "history"
        elif i < 24:
            phase = "tests"
        elif i < 32:
            phase = "results"
        else:
            phase = "plan"

        # Decide which term to use
        # Early on, use the main complaint more; later, mix in others
        if phase in ("chief", "history") or random.random() < 0.3:
            eng = main_eng
            spa = main_spa
        else:
            eng, spa = pick_other_term()

        if not eng and not spa:
            continue

        # Alternate doctor (EN) and patient (ES) segments
        if i % 2 == 0:
            # Doctor speaks English → interpret EN→ES
            # Adjust templates slightly depending on phase, but all are "safe"
            if phase == "chief":
                template = random.choice([
                    "I’m concerned about your problem with {term}. When did it start?",
                    "Tell me more about your problem with {term}.",
                    "What brought you to the emergency room today regarding your {term}?"
                ])
            elif phase == "history":
                template = random.choice([
                    "Has the problem with {term} gotten worse in the last few days?",
                    "Does your problem with {term} affect your daily activities?",
                    "Have you had this problem with {term} before?"
                ])
            elif phase == "tests":
                template = random.choice([
                    "Because of your problem with {term}, we need to run some tests.",
                    "Due to your history of {term}, I’d like to order imaging and blood work.",
                    "Your problem with {term} could be serious, so we must check it carefully."
                ])
            elif phase == "results":
                template = random.choice([
                    "Your test results help explain your problem with {term}.",
                    "The imaging results show changes related to your {term}.",
                    "Based on the tests, your {term} doesn’t appear to be life-threatening."
                ])
            else:  # plan
                template = random.choice([
                    "We will prescribe medication to help with your {term}.",
                    "If your {term} gets worse, you must return to the emergency room.",
                    "This issue with {term} may improve with rest and physical therapy."
                ])

            text = template.format(term=eng if eng else "the problem")
            segments.append({
                "speaker": "Doctor",
                "src_lang": "en",
                "dst_lang": "es",
                "text": text,
                "term_eng": eng,
                "term_spa": spa,
            })
        else:
            # Patient speaks Spanish → interpret ES→EN
            if phase == "chief":
                template = random.choice([
                    "Tengo un problema con {term} desde hace varios días.",
                    "Vine hoy por este problema con {term}.",
                    "Este problema con {term} empezó de repente."
                ])
            elif phase == "history":
                template = random.choice([
                    "El problema con {term} empeora cuando camino o subo escaleras.",
                    "A veces el problema con {term} mejora, pero luego regresa.",
                    "Por el problema con {term} no puedo trabajar bien."
                ])
            elif phase == "tests":
                template = random.choice([
                    "¿Me van a hacer estudios por este problema con {term}?",
                    "Me preocupa que este problema con {term} salga mal en los estudios.",
                    "Quiero que me expliquen bien los resultados de los estudios sobre {term}."
                ])
            elif phase == "results":
                template = random.choice([
                    "¿Entonces el problema con {term} no es algo grave?",
                    "¿El doctor ya vio los resultados sobre mi problema con {term}?",
                    "Me tranquiliza saber que el problema con {term} no pone en riesgo mi vida."
                ])
            else:  # plan
                template = random.choice([
                    "Si el problema con {term} empeora, ¿tengo que regresar a urgencias?",
                    "¿Cuánto tiempo va a durar este problema con {term}?",
                    "Espero que con el tratamiento se quite este problema con {term}."
                ])

            text = template.format(term=spa if spa else "este problema")
            segments.append({
                "speaker": "Paciente",
                "src_lang": "es",
                "dst_lang": "en",
                "text": text,
                "term_eng": eng,
                "term_spa": spa,
            })

    return segments[:num_segments]


# ===================== GUI CLASS ==========================

class ExamGUI:
    def __init__(self, root, model, entries):
        self.root = root
        self.model = model
        self.entries = entries

        self.is_recording = False
        self.audio_frames = []
        self.audio_queue = queue.Queue()
        self.stream = None

        self.segments = []
        self.current_index = -1

        self._build_ui()

    def _build_ui(self):
        self.root.title("Glossary Exam Simulator (40 segments)")
        self.root.geometry("900x600")

        self.status_var = tk.StringVar(value="Click 'New Exam (40)' to start.")
        self.segment_var = tk.StringVar(value="Segment: - / -")

        # Top bar: exam controls
        top_frame = ttk.Frame(self.root)
        top_frame.pack(fill="x", pady=5, padx=10)

        new_exam_btn = ttk.Button(top_frame, text="New Exam (40)", command=self.new_exam)
        new_exam_btn.pack(side="left", padx=5)

        next_btn = ttk.Button(top_frame, text="Next Segment ▶", command=self.next_segment)
        next_btn.pack(side="left", padx=5)

        seg_label = ttk.Label(top_frame, textvariable=self.segment_var)
        seg_label.pack(side="right")

        # Status label
        status_label = ttk.Label(self.root, textvariable=self.status_var)
        status_label.pack(pady=5)

        # Source text (what you must interpret)
        ttk.Label(self.root, text="Source line (interpret this):").pack(anchor="w", padx=10)
        self.source_box = scrolledtext.ScrolledText(self.root, height=4, wrap=tk.WORD)
        self.source_box.pack(fill="x", padx=10, pady=5)
        self.source_box.configure(state="disabled")

        # Listen button (visual) + space bindings
        self.listen_button = ttk.Button(self.root, text="HOLD SPACE to interpret")
        self.listen_button.pack(pady=10, ipadx=10, ipady=10)

        # Mouse optional (you can comment out if you only want SPACE)
        self.listen_button.bind("<ButtonPress-1>", self.start_recording)
        self.listen_button.bind("<ButtonRelease-1>", self.stop_recording)

        # SPACE = push-to-talk
        self.root.bind_all("<KeyPress-space>", self.start_recording)
        self.root.bind_all("<KeyRelease-space>", self.stop_recording)

        # Transcript box
        ttk.Label(self.root, text="Your interpretation (transcribed):").pack(anchor="w", padx=10)
        self.transcript_box = scrolledtext.ScrolledText(self.root, height=5, wrap=tk.WORD)
        self.transcript_box.pack(fill="x", padx=10, pady=5)

        # Matches box (terms found + term summary at the end)
        ttk.Label(self.root, text="Matches / Exam terms:").pack(anchor="w", padx=10)
        self.matches_box = scrolledtext.ScrolledText(self.root, height=10, wrap=tk.WORD)
        self.matches_box.pack(fill="both", expand=True, padx=10, pady=5)

    # ---------- Exam control ----------

    def new_exam(self):
        self.segments = generate_exam_conversation(self.entries, num_segments=40)
        self.current_index = 0
        if not self.segments:
            self.status_var.set("No usable entries in glossary.")
            return
        self.status_var.set("Exam started. Read the source line, then interpret with SPACE.")
        self.show_current_segment()

    def next_segment(self):
        if not self.segments:
            self.status_var.set("No exam loaded. Click 'New Exam (40)' first.")
            return
        if self.current_index < len(self.segments) - 1:
            self.current_index += 1
            self.show_current_segment()
        else:
            self.status_var.set("Exam finished. Review the terms below.")
            self.show_term_summary()

    def show_current_segment(self):
        if not self.segments or self.current_index < 0:
            self.segment_var.set("Segment: - / -")
            return

        seg = self.segments[self.current_index]
        total = len(self.segments)
        direction = "EN→ES" if seg["src_lang"] == "en" else "ES→EN"
        header = f"Segment {self.current_index + 1} / {total} – {seg['speaker']} ({direction})"
        self.segment_var.set(header)
        self.status_var.set("Read the source line, then hold SPACE to interpret.")

        self.source_box.configure(state="normal")
        self.source_box.delete("1.0", tk.END)
        self.source_box.insert(tk.END, seg["text"])
        self.source_box.configure(state="disabled")

        # Clear previous transcript/matches for fresh attempt
        self.transcript_box.delete("1.0", tk.END)
        self.matches_box.delete("1.0", tk.END)

    def show_term_summary(self):
        unique = {}
        for seg in self.segments:
            key = (seg["term_eng"], seg["term_spa"])
            unique[key] = seg

        self.matches_box.delete("1.0", tk.END)
        self.matches_box.insert(tk.END, "Terms used in this exam (mark which were hard in your notes):\n")
        self.matches_box.insert(tk.END, "-" * 50 + "\n")
        for (eng, spa) in unique.keys():
            if not eng and not spa:
                continue
            self.matches_box.insert(tk.END, f"English: {eng}\nSpanish: {spa}\n")
            self.matches_box.insert(tk.END, "-" * 50 + "\n")

    # ---------- Audio / transcription ----------

    def start_recording(self, event=None):
        if self.is_recording:
            return
        self.is_recording = True
        self.audio_frames = []
        self.audio_queue = queue.Queue()
        self.status_var.set("Listening... (release SPACE to stop)")

        def callback(indata, frames, time_info, status):
            if status:
                print(status)
            try:
                self.audio_queue.put_nowait(indata.copy())
            except queue.Full:
                pass

        self.stream = sd.InputStream(samplerate=SAMPLE_RATE, channels=CHANNELS, callback=callback)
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

        audio = np.concatenate(self.audio_frames, axis=0).flatten()
        threading.Thread(target=self._process_audio, args=(audio,), daemon=True).start()

    def _process_audio(self, audio):
        try:
            wav_path = save_temp_wav(audio)
            segments, info = self.model.transcribe(wav_path, beam_size=1, language=None)
            try:
                os.remove(wav_path)
            except OSError:
                pass

            text = " ".join(seg.text for seg in segments).strip()
            if not text:
                self._update_ui("", "Nothing recognized.", [])
                return

            lang = detect_language(text)
            matches = find_matches(self.entries, text, lang)
            lang_label = "English" if lang == "en" else "Spanish"
            status_text = f"Transcript language (detected): {lang_label}"

            self._update_ui(text, status_text, matches)
        except Exception as e:
            self._update_ui("", f"Error: {e}", [])

    def _update_ui(self, transcript, status, matches):
        def update():
            self.status_var.set(status)

            self.transcript_box.delete("1.0", tk.END)
            self.transcript_box.insert(tk.END, transcript)

            self.matches_box.delete("1.0", tk.END)
            if not matches:
                self.matches_box.insert(tk.END, "No glossary terms detected in your interpretation.\n")
            else:
                self.matches_box.insert(tk.END, "Terms detected in your interpretation:\n")
                self.matches_box.insert(tk.END, "-" * 50 + "\n")
                for m in matches:
                    self.matches_box.insert(tk.END, "English: " + m["eng_raw"] + "\n")
                    self.matches_box.insert(tk.END, "Spanish: " + m["spa_raw"] + "\n")
                    self.matches_box.insert(tk.END, "-" * 50 + "\n")

        self.root.after(0, update)


def main():
    if not os.path.exists(CSV_PATH):
        print(f"❌ CSV not found: {CSV_PATH}")
        return

    print("📚 Loading glossary from CSV...")
    entries = load_glossary_from_csv(CSV_PATH)
    print(f"✅ Loaded {len(entries)} terms.")

    print("🧠 Loading faster-whisper model...")
    model = WhisperModel(MODEL_SIZE, device="cpu")
    print("✅ Model ready. Launching Exam GUI...")

    root = tk.Tk()
    app = ExamGUI(root, model, entries)
    root.mainloop()


if __name__ == "__main__":
    main()
