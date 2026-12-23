"""DialGen local portrait studio. Importing the module never starts a job."""
import warnings

warnings.filterwarnings("ignore", category=DeprecationWarning)

from starlette.exceptions import StarletteDeprecationWarning

warnings.filterwarnings("ignore", category=StarletteDeprecationWarning)

import json
import math
from collections import deque
from statistics import median
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from uuid import uuid4
import wave

os.environ.update(GRADIO_ANALYTICS_ENABLED="False", HF_HUB_OFFLINE="1",
                  GRADIO_SERVER_NAME="127.0.0.1", GRADIO_SHARE="False",
                  NO_PROXY="127.0.0.1,localhost", PYTHONUTF8="1")
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))

import gradio as gr
import process_audio as audio
from generate_video import GRAPH, server, trim_frames, validate_wan_inputs, window_plan
from recipe import RECIPE, EXPORT

CONFIG = ROOT / "config/recipe.json"
OUT = ROOT / "output"
STUDIO = OUT / "temp" / "studio"
COMFY_LOG = STUDIO / "comfy.log"
PRESETS = [
    ("TikTok / Reels / Snap · 9:16 · 1080 × 1920", "tiktok"),
    ("Instagram Post · 4:5 · 1080 × 1350", "insta"),
    ("Carré · 1:1 · 1080 × 1080", "square"),
    ("Paysage · 16:9 · 1920 × 1080", "landscape"),
]
def studio_choices():
    return [("✨ Studio IA Expressif (Style Instagram - Local GPU) [expressive:default_fr]"
             if v == "expressive:default_fr" else f"Studio IA · {v.split(':', 1)[1]} (local GPU)", v)
            for v in audio.expressive_voices()]


VOICES = studio_choices()
initial_voice = RECIPE["audio"]["voice"]
if initial_voice.startswith("expressive:") and initial_voice not in audio.expressive_voices():
    initial_voice = VOICES[0][1]
voice_info = "CosyVoice2 reste local. Edge envoie le texte français à Microsoft."
edge_choices = audio.EDGE_VOICES
if initial_voice in edge_choices:
    try:
        catalog = audio.edge_catalog()
        edge_choices = [v for v in edge_choices if v in catalog]
        if initial_voice not in edge_choices:
            fallback = VOICES[0][1]
            voice_info += f" {initial_voice} indisponible. {fallback} présélectionnée pour cette session."
            initial_voice = fallback
    except RuntimeError as exc:
        voice_info += f" {exc}"
VOICES += [(f"Edge · {v} (en ligne)", v) for v in edge_choices]


def workspace():
    folder = STUDIO / uuid4().hex
    folder.mkdir(parents=True)
    return folder


def preview(source):
    if not source:
        return None
    target = workspace() / "source.mp3"
    audio.convert(Path(source), target, "-c:a", "libmp3lame", "-b:a", "192k")
    return str(target)


def discard_preview(previous):
    """Only remove the private studio WAV held in this session's server-side state."""
    if not previous:
        return
    wav = Path(previous[-1]).resolve()
    if (wav.parent.parent == STUDIO.resolve() and re.fullmatch(r"[a-f0-9]{32}", wav.parent.name)
            and re.fullmatch(r"fr_(?:\d{8}_\d{6}_)?[a-f0-9]{32}\.wav", wav.name)):
        wav.unlink(missing_ok=True)


def speech(text, voice, speed, pitch, dynamic, style, temperature, comma_pause_ms, period_pause_ms):
    if not text or not text.strip():
        raise gr.Error("Saisissez ou traduisez le texte français.")
    folder = workspace()
    try:
        audio.synthesize(text.strip(), voice, speed, folder, pitch, dynamic, style, temperature, comma_pause_ms, period_pause_ms)
    except (ValueError, RuntimeError) as exc:
        raise gr.Error(str(exc)) from exc
    wav = folder / "translated_speech_fr.wav"
    stamp = time.strftime("%Y%m%d_%H%M%S")
    path = str(wav.rename(folder / f"fr_{stamp}_{folder.name}.wav"))
    return path, (text.strip(), voice, speed, pitch, dynamic, style, temperature, comma_pause_ms, period_pause_ms, path)


def import_reference(wav, transcript):
    if not wav:
        raise gr.Error("Ajoutez un WAV de référence.")
    source = Path(wav)
    if source.suffix.lower() != ".wav":
        raise gr.Error("La voix de référence doit être un fichier WAV.")
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", source.stem).strip("_")
    if not stem:
        raise gr.Error("Nom de fichier WAV invalide.")
    target = audio.VOICE_DIR / f"{stem}.wav"
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    target_txt = target.with_suffix(".txt")
    if transcript:
        transcript_source = Path(transcript)
        if transcript_source.suffix.lower() != ".txt":
            raise gr.Error("La transcription doit être un fichier TXT.")
        target_txt.write_text(transcript_source.read_text(encoding="utf-8").strip(),
                             encoding="utf-8")
    else:
        target_txt.unlink(missing_ok=True)
    value = f"expressive:{stem}"
    choices = studio_choices() + [item for item in VOICES if not item[1].startswith("expressive:")]
    return gr.update(choices=choices, value=value), f"Voix importée · {stem}"


def voice_preview(path, voice):
    return gr.update(value=path, label=f"Voix française · {voice}")


def refresh_voice(text, voice, speed, pitch, dynamic, style, temperature, comma_pause_ms, period_pause_ms, previous, progress=gr.Progress()):
    yield gr.update(value=None, label="Voix française"), None
    discard_preview(previous)
    progress(0.1, desc=f"Synthèse · {voice}")
    path, state = speech(text, voice, speed, pitch, dynamic, style, temperature, comma_pause_ms, period_pause_ms)
    yield voice_preview(path, voice), state


def translate(source, voice, speed, pitch, dynamic, style, temperature, comma_pause_ms, period_pause_ms, progress=gr.Progress()):
    if not source:
        raise gr.Error("Ajoutez une source anglaise.")
    progress(0.05, desc="Extraction de la voix")
    with tempfile.TemporaryDirectory(dir=ROOT / "output") as tmp:
        wav = audio.extract(Path(source), Path(tmp))
        progress(0.2, desc="Transcription anglaise · Whisper")
        try:
            english = audio.transcribe(wav)
        finally:
            audio.whisper.cache_clear()
    progress(0.55, desc="Traduction locale · Ollama ou Argos")
    french = audio.translate(english)
    progress(0.85, desc=f"Synthèse française · {audio.engine_for(voice).title()}")
    path, state = speech(french, voice, speed, pitch, dynamic, style, temperature, comma_pause_ms, period_pause_ms)
    return french, voice_preview(path, voice), state


def save_recipe(voice, speed, pitch, dynamic, style, temperature, comma_pause_ms, period_pause_ms, seconds, full, preset, lip, motion, cfg, trim, positive, negative):
    data = json.loads(CONFIG.read_text(encoding="utf-8"))
    data["audio"].update(tts_engine=audio.engine_for(voice), voice=voice, speech_rate=speed,
                         pitch_hz=int(pitch), dynamic_style=dynamic, style=style, temperature=temperature,
                         comma_pause_ms=int(comma_pause_ms), period_pause_ms=int(period_pause_ms))
    data["facial"].update(lip_sync_weight=lip, motion_scale=motion, text_cfg=cfg,
                          trim_start=trim, preroll_frames=trim_frames(trim), positive_prompt=positive,
                          negative_prompt=negative)
    data["export"].update(test_seconds=int(seconds), full_audio=full, default_preset=preset)
    with tempfile.NamedTemporaryFile("w", dir=CONFIG.parent, encoding="utf-8", delete=False) as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.write("\n")
    Path(f.name).replace(CONFIG)
    return "Réglages enregistrés dans config/recipe.json. Ils seront repris au prochain démarrage."


def cut_audio(path, seconds, full):
    if full:
        return Path(path)
    dest = workspace() / "test.wav"
    audio.convert(Path(path), dest, "-t", str(seconds), "-ar", "24000", "-ac", "1", "-c:a", "pcm_s16le")
    return dest


def run_script(name, args):
    """Stream both CLI messages and ComfyUI's carriage-return progress lines."""
    log = STUDIO / "job.log"
    positions = {log: 0, COMFY_LOG: COMFY_LOG.stat().st_size if COMFY_LOG.exists() else 0}
    command = [sys.executable, "-Bu", str(ROOT / "scripts" / name), *map(str, args)]
    with log.open("wb") as writer, subprocess.Popen(
        command, cwd=ROOT, stdout=writer, stderr=subprocess.STDOUT
    ) as proc:
        while True:
            status = proc.poll()
            for file, pos in positions.items():
                if not file.exists():
                    continue
                with file.open("rb") as reader:
                    reader.seek(pos)
                    lines = reader.read().decode("utf-8", "replace").splitlines()
                    positions[file] = reader.tell()
                for line in lines:
                    if re.search(r"Sampling audio indices|Saving \d+ generated|^RealESRGAN:|"
                                 r"^InfiniteTalk:|^motion=|^PTS verified|^Video:|^Wav2Vec:|"
                                 r"^\[ERROR\]|Error:|^face mean|^mouth mean", line):
                        yield line.strip()
            if status is not None:
                if status:
                    raise gr.Error(log.read_text(encoding="utf-8", errors="replace")[-1100:])
                return
            time.sleep(1)


active_stops = {}
clocks = {}


def minutes(seconds):
    m, s = divmod(int(seconds), 60)
    return f"{m:02}:{s:02}"


class RenderClock:
    def __init__(self):
        self.started = self.last = time.monotonic()
        self.samples = deque(maxlen=6)
        self.phase = None
        self.deadline = None
        self.window_end = None

    def begin(self, phase):
        self.phase = phase
        self.last = time.monotonic()
        self.window_end = None
        self.deadline = None
        self.done = 0
        self.samples.clear()

    def sampling_eta(self, line, index, done, total, windows):
        # tqdm reports the remaining time for this window, not the whole job.
        match = re.search(r"<((?:\d+:)?\d+:\d+)", line)
        if not match or not done or done >= total or not 0 <= index < windows:
            return
        seconds = 0
        for field in match[1].split(":"):
            seconds = seconds * 60 + int(field)
        if seconds:
            self.window_end = time.monotonic() + seconds
            future = (windows - index - 1) * total
            self.deadline = self.window_end + future * seconds / (total - done)

    def observe(self, done, total, tail=0):
        if done <= self.done or done > total:
            return
        now = time.monotonic()
        interval = (now - self.last) / (done - self.done)
        if interval < .1 and done < total:
            return
        self.samples.append(interval)
        self.last, self.done = now, done
        self.deadline = now + median(self.samples) * (total - done + tail)

    def display(self, final=None):
        now = time.monotonic()
        elapsed = now - self.started
        if final:
            return f"**{final} en {minutes(elapsed)}** ({elapsed:.1f} s)"
        eta = {"animation": "Chargement / décodage", "upscale": "Agrandissement",
               "export": "Encodage et contrôle"}.get(self.phase, "Préparation")
        if self.deadline and self.deadline > now:
            eta = minutes(math.ceil(self.deadline - now))
        elif self.deadline:
            eta += f" · +{minutes(now - self.deadline)}"
        detail = ""
        if self.window_end and self.window_end > now:
            detail = f" · Fenêtre ComfyUI **{minutes(math.ceil(self.window_end - now))}**"
        label = "ETA animation" if self.phase == "animation" else "Temps restant estimé"
        return f"Temps écoulé **{minutes(elapsed)}** · {label} **{eta}**{detail}"


def tick(request: gr.Request):
    clock = clocks.get(request.session_hash)
    return clock.display() if clock else gr.skip()


def stop_render(request: gr.Request):
    marker = active_stops.get(request.session_hash)
    if marker is None:
        return "Aucun calcul à arrêter. Un export final déjà lancé se termine normalement."
    marker.touch()
    return "Arrêt demandé · récupération des images disponibles…"


def meter(percent, label):
    return (f'<strong>{percent} % · {label}</strong>'
            f'<progress style="width:100%;accent-color:#59e5c4" max="100" value="{percent}"></progress>')


def render(images, index, text, state, voice, speed, pitch, dynamic, style, temperature, comma_pause_ms, period_pause_ms, seconds, full, preset, lip, motion,
           cfg, trim, positive, negative, request: gr.Request, progress=gr.Progress()):
    session = request.session_hash
    partial = OUT / f"extrait_{uuid4().hex[:12]}.mp4"
    marker = partial.with_suffix(".stop")
    active_stops[session] = marker
    clock = clocks[session] = RenderClock()
    try:
        first = True
        for row in render_job(images, index, text, state, voice, speed, pitch, dynamic, style, temperature, comma_pause_ms, period_pause_ms, seconds, full, preset,
                              lip, motion, cfg, trim, positive, negative, progress, partial, session):
            yield (*row, clock.display(), gr.Timer(1, active=True) if first else gr.skip())
            first = False
        final = "✅ Terminé" if clock.phase == "export" else "Arrêté"
        yield (*([gr.skip()] * 7), clock.display(final), gr.Timer(1, active=False))
    finally:
        clocks.pop(session, None)
        active_stops.pop(session, None)
        marker.unlink(missing_ok=True)


def render_job(images, index, text, state, voice, speed, pitch, dynamic, style, temperature, comma_pause_ms, period_pause_ms, seconds, full, preset, lip, motion,
               cfg, trim, positive, negative, progress, partial, session):
    if not images:
        raise gr.Error("Ajoutez une photo de référence.")
    index = int(index or 0)
    if not 0 <= index < len(images):
        raise gr.Error("Sélectionnez une photo dans la galerie.")
    photo = Path(images[index][0])
    messages = [f"Portrait {index + 1} · {preset} · 25 i/s"]
    progress(0.02, desc="Préparation de la voix")
    yield messages[0], None, None, gr.skip(), state, meter(2, "Préparation de la voix"), ""
    key = (text.strip(), voice, speed, pitch, dynamic, style, temperature, comma_pause_ms, period_pause_ms)
    if not state or tuple(state[:-1]) != key or not Path(state[-1]).exists():
        discard_preview(state)
        path, state = speech(*key)
        messages.append("Voix actualisée avec le texte affiché.")
    else:
        path = state[-1]
    wav = cut_audio(path, seconds, full)
    frames = trim_frames(trim)
    messages.append(f"Coupe vidéo · {frames} images ({frames/25:.2f} s) · son conservé dès 00:00")
    common = ["--preset", preset, "--audio", wav, "--preroll-frames", frames]
    if partial.with_suffix(".stop").exists():
        yield messages[0], None, None, voice_preview(path, voice), state, meter(2, "Arrêté avant animation"), ""
        return
    with wave.open(str(wav)) as src:
        count = math.ceil(src.getnframes() * 25 / src.getframerate()) + frames
    graph = json.loads(GRAPH.read_text(encoding="utf-8"))
    validate_wan_inputs(graph)
    settings = graph["6"]["inputs"]
    window, windows = window_plan(settings, count)
    stride = window - settings["motion_frame"]
    steps_per_window = graph["14"]["inputs"]["steps"]
    total_steps = windows * steps_per_window
    clock = clocks[session]
    clock.begin("animation")
    animation_end = clock.last
    live_steps = False
    generation = [*common, "--partial-output", partial, "--image", photo, "--motion-scale", motion,
                  "--lip-sync-weight", lip, "--text-cfg", cfg,
                  "--positive-prompt=" + positive, "--negative-prompt=" + negative]
    filename = f"dialgen_{preset}_{time.strftime('%Y%m%d_%H%M%S')}_{uuid4().hex[:6]}.mp4"
    steps = [
        ("generate_video.py", generation, 0.1, "Cadrage et animation · InfiniteTalk"),
        ("export_final.py", [*common, "--output-name", filename], 0.94, "Encodage et contrôle 1080p"),
    ]
    for script, args, fraction, label in steps:
        if script == "export_final.py":
            active_stops.pop(session, None)
            clock.begin("export")
        progress(fraction, desc=label)
        messages.append(label)
        yield "\n".join(messages[-10:]), None, None, voice_preview(path, voice), state, meter(round(fraction*100), label), ""
        stopped = False
        for line in run_script(script, args):
            messages.append(line)
            sample = re.search(r"Sampling audio indices (\d+)-.*?\|\s*(\d+)/(\d+)", line)
            saved_frames = re.match(r"InfiniteTalk: (\d+) images", line)
            event = re.match(r"InfiniteTalk: step (\d+)", line)
            if event and clock.phase == "animation":
                live_steps = True
                done = min(total_steps, int(event[1]))
                clock.observe(done, total_steps)
                fraction = max(fraction, .10 + .66 * done / total_steps)
                label = f"Animation · étape {done}/{total_steps}"
            if sample and clock.phase == "animation":
                start, done, total = map(int, sample.groups())
                step = start // stride
                if not live_steps:
                    clock.observe(step * total + done, windows * total)
                clock.sampling_eta(line, step, done, total, windows)
                fraction = max(fraction, min(.76, .10 + .66 * (step + done / total) / windows))
                label = f"Animation · séquence {step+1}/{windows}"
            if saved_frames:
                saved_count = min(count, int(saved_frames[1]))
                if saved_count == count and clock.phase == "animation":
                    clock.begin("upscale")
                fraction = max(fraction, .10 + .66 * saved_count / count)
                label = f"Animation · {max(0,saved_count-frames)/25:.2f} s disponibles"
            if line == "InfiniteTalk: arrêt confirmé":
                stopped = True
            if line.startswith("RealESRGAN:"):
                done, total = map(int, line.split()[-1].split("/"))
                if clock.phase != "upscale":
                    clock.begin("upscale")
                    clock.last = animation_end
                clock.observe(done, total)
                fraction = 0.76 + 0.17 * done / total
                label = "Agrandissement · RealESRGAN"
            progress(fraction, desc=label)
            if clock.phase == "animation":
                animation_end = time.monotonic()
            yield ("\n".join(messages[-10:]), gr.skip(), gr.skip(), gr.skip(), gr.skip(),
                   meter(round(fraction*100), label), gr.skip())
        if stopped:
            result = str(partial) if partial.exists() else None
            info = "Extrait disponible en résolution native" if result else "Aucune image décodée après la coupe"
            yield "\n".join(messages[-10:]), result, result, voice_preview(path, voice), state, meter(round(fraction*100), "Arrêté"), info
            return
    result = str(OUT / filename)
    progress(1, desc="Export terminé")
    yield "\n".join(messages[-9:] + [filename]), result, result, voice_preview(path, voice), state, meter(100, "Terminé"), ""


def select_photo(evt: gr.SelectData):
    return int(evt.index), f"Photo active · {evt.index + 1}"


CSS = """
.gradio-container {max-width:1680px!important;margin:auto;background:#0a0e17!important}
body,.dark {background:#0a0e17!important;color-scheme:dark}
#mast {padding:18px 4px 20px;border-bottom:1px solid #293345;margin-bottom:12px}
#mast h1 {font-size:30px;font-weight:720;letter-spacing:-1px;margin:0}
#mast span {color:#59e5c4}
#mast small {color:#99a9c2;font-size:13px;letter-spacing:.5px}
.panel {background:#111826;border:1px solid #293446;padding:17px;border-radius:16px}
.panel h2 {font-size:18px!important;letter-spacing:-.3px}
#generate, #translate {background:#59e5c4!important;color:#081b18!important;font-weight:700}
#journal textarea {font:12px/1.6 Consolas, monospace!important;color:#9be7da}
#screen video {object-fit:contain!important;background:#080b12}
"""
THEME = gr.themes.Base(primary_hue="teal", neutral_hue="slate",
                       font=["Segoe UI", "Arial", "sans-serif"], font_mono=["Consolas", "monospace"])
facial = RECIPE["facial"]
sound = RECIPE["audio"]
shared = dict(concurrency_id="pipeline", concurrency_limit=1)
with gr.Blocks(title="DialGen · Studio local", analytics_enabled=False, fill_width=True) as demo:
    gr.HTML('<div id="mast"><h1>Dial<span>Gen</span> &nbsp; Studio</h1>'
            '<small>LOCAL &nbsp; / &nbsp; ANGLAIS → FRANÇAIS &nbsp; / &nbsp; 1080p · 25 i/s</small></div>')
    state = gr.State(None)
    active = gr.State(0)
    with gr.Row(equal_height=False):
        with gr.Column(min_width=320, elem_classes="panel"):
            gr.Markdown("## 01 &nbsp; Sources et voix")
            source = gr.File(label="Audio ou vidéo en anglais", file_types=[".mp4", ".mp3", ".wav"])
            original = gr.Audio(label="Écouter la source", interactive=False)
            photos = gr.Gallery(label="Portraits · cliquez pour choisir", type="filepath",
                                sources=["upload"], file_types=["image"], interactive=True,
                                columns=4, rows=1, height=170, object_fit="contain", allow_preview=True)
            selected = gr.Markdown("La première photo est utilisée par défaut.")
            voice = gr.Dropdown(VOICES, value=initial_voice, label="Voix française",
                                filterable=False, info=voice_info)
            def refresh_references(current):
                choices = studio_choices() + [item for item in VOICES if not item[1].startswith("expressive:")]
                selected = current if any(v == current for _, v in choices) else choices[0][1]
                return gr.update(choices=choices, value=selected)

            rescan = gr.Button("Actualiser les références WAV", size="sm")
            rescan.click(refresh_references, voice, voice, queue=False)
            reference = gr.File(label="Importer ma voix de référence (.wav)",
                                file_types=[".wav"])
            reference_text = gr.File(label="Transcription optionnelle (.txt)",
                                     file_types=[".txt"])
            import_reference_btn = gr.Button("Importer et sélectionner cette voix", size="sm")
            import_status = gr.Markdown()
            studio = initial_voice.startswith("expressive:")
            low, high = (.85, 1.25) if studio else (.8, 1.3)
            speed = gr.Slider(low, high, value=min(high, max(low, sound["speech_rate"])),
                              step=0.01, label="Vitesse de parole")
            style = gr.Dropdown(audio.STYLES, value=sound.get("style", "warm"), visible=studio,
                                label="Style / Émotion vocale")
            temperature = gr.Slider(.3, 1, step=.01, value=sound.get("temperature", .5),
                                    visible=studio, label="Expressivité / Respiration",
                                    info="Une température plus élevée augmente la variété des intonations.")
            pitch = gr.Slider(-15, 20, step=1, value=sound.get("pitch_hz", 4),
                              label="Variation de ton / Intonation (Hz)", visible=initial_voice in audio.EDGE_VOICES,
                              info="Edge · décalage global de la hauteur de voix")
            dynamic = gr.Checkbox(visible=initial_voice in audio.EDGE_VOICES,
                                  value=sound.get("dynamic_style", False), label="Style oral dynamique",
                                  info="Adapte la ponctuation pour la lecture sans modifier le texte affiché.")
            comma_pause_ms = gr.Slider(0, 800, step=25, precision=0, visible=studio,
                                       value=sound.get("comma_pause_ms", 120), label="Pause aux virgules (ms)",
                                       info="Virgules et points-virgules entre les blocs.")
            period_pause_ms = gr.Slider(0, 1500, step=50, precision=0, visible=studio,
                                        value=sound.get("period_pause_ms", 240), label="Pause aux points (ms)",
                                        info="Points, exclamations et questions entre les blocs.")

            def voice_controls(v, rate):
                edge = v in audio.EDGE_VOICES
                expressive = v.startswith("expressive:")
                lo, hi = (.85, 1.25) if expressive else (.8, 1.3)
                return (gr.update(visible=edge), gr.update(visible=edge),
                        gr.update(visible=expressive), gr.update(visible=expressive),
                        gr.update(visible=expressive), gr.update(visible=expressive),
                        gr.update(minimum=lo, maximum=hi, value=min(hi, max(lo, rate))))

            voice.change(voice_controls, [voice, speed], [pitch, dynamic, style, temperature, comma_pause_ms, period_pause_ms, speed], queue=False)
            translate_btn = gr.Button("1. Traduire & Générer l'Audio FR", variant="primary", elem_id="translate")
            text = gr.Textbox(label="Traduction française · modifiable", lines=5,
                              placeholder="Corrigez la traduction ou saisissez directement votre texte.")
            replay = gr.Button("Régénérer l’audio · sans retraduire")
            french = gr.Audio(label="Écouter la voix française", interactive=False)
            voice.input(lambda v: gr.update(value=None, label=f"À actualiser · {v}"),
                        voice, french, queue=False)
        with gr.Column(min_width=320, elem_classes="panel"):
            gr.Markdown("## 02 &nbsp; Réglages du portrait")
            seconds = gr.Slider(2, 60, step=1, value=EXPORT["test_seconds"], label="Durée du rendu (secondes)",
                                interactive=not EXPORT["full_audio"])
            full = gr.Checkbox(value=EXPORT["full_audio"], label="Durée complète de l’audio")
            preset = gr.Dropdown(PRESETS, value=EXPORT["default_preset"], label="Preset réseau social")
            lip = gr.Slider(0.5, 5, step=0.01, value=facial["lip_sync_weight"], label="Intensité Lip-Sync · poids audio")
            motion = gr.Slider(0.1, 2, step=0.01, value=facial["motion_scale"], label="Amplitude tête et corps",
                               info="Agit sur le poids de la photo de référence.")
            cfg = gr.Slider(1, 7, step=0.05, value=facial["text_cfg"], label="Guidage texte et expression · CFG")
            trim = gr.Slider(0, 1, step=0.01, value=facial.get("trim_start", facial["preroll_frames"] / 25),
                             label="Trim début vidéo (secondes)", info="Coupe à l’image supérieure à 25 i/s. 0,90 s donne 23 images.")
            positive = gr.Textbox(value=facial["positive_prompt"], lines=4, label="Prompt positif")
            negative = gr.Textbox(value=facial["negative_prompt"], lines=3, label="Prompt négatif")
            save = gr.Button("Sauvegarder ces réglages comme recette par défaut")
            saved = gr.Markdown()
        with gr.Column(min_width=320, elem_classes="panel"):
            gr.Markdown("## 03 &nbsp; Rendu et export")
            generate = gr.Button("2. Générer la Vidéo 1080p (Image + Son)", variant="primary", elem_id="generate")
            bar = gr.HTML(meter(0, "En attente"))
            timing = gr.Markdown("Temps écoulé **00:00** · Temps restant estimé **—**")
            timer = gr.Timer(1, active=False)
            timer.tick(tick, outputs=timing, queue=False, show_progress="hidden")
            stop_btn = gr.Button("Arrêter et garder l’extrait", variant="stop")
            stop_info = gr.Markdown()
            gr.Markdown("Progression estimée. Extrait avec son disponible après la première séquence décodée, avant agrandissement.")
            logs = gr.Textbox(label="Journal en direct", lines=7, interactive=False, elem_id="journal")
            video = gr.Video(label="Vidéo finale ou extrait", interactive=False, height=520, elem_id="screen")
            download = gr.DownloadButton("Télécharger le MP4", value=None)
    vocal = [voice, speed, pitch, dynamic, style, temperature, comma_pause_ms, period_pause_ms]
    settings = [*vocal, seconds, full, preset, lip, motion, cfg, trim, positive, negative]
    source.change(lambda f: (preview(f), "", None, None), source, [original, text, french, state])
    photos.upload(lambda: (0, "Photo active · 1"), outputs=[active, selected], queue=False)
    photos.select(select_photo, outputs=[active, selected], queue=False)
    full.change(lambda enabled: gr.update(interactive=not enabled), full, seconds, queue=False)
    translate_btn.click(translate, [source, *vocal], [text, french, state], **shared)
    import_reference_btn.click(import_reference, [reference, reference_text],
                               [voice, import_status], queue=False)
    replay.click(refresh_voice, [text, *vocal, state], [french, state], **shared)
    save.click(save_recipe, settings, saved)
    rendering = generate.click(render, [photos, active, text, state, *settings],
                   [logs, video, download, french, state, bar, stop_info, timing, timer],
                   show_progress="hidden", **shared)
    rendering.failure(lambda: (gr.Timer(1, active=False), "Rendu interrompu sur erreur"),
                      outputs=[timer, timing], queue=False)
    stop_btn.click(stop_render, outputs=stop_info, queue=False, show_progress="hidden")


if __name__ == "__main__":
    STUDIO.mkdir(parents=True, exist_ok=True)
    with COMFY_LOG.open("wb") as log, server(log):
        demo.queue().launch(server_name="127.0.0.1", server_port=7860, share=False,
                            inbrowser=True, show_error=True, enable_monitoring=False,
                            theme=THEME, css=CSS, footer_links=[],
                            js="() => {document.body.classList.add('dark')}")
