"""Expressive Turkish narration with Chatterbox Multilingual (MIT), each line checked with Whisper.
usage: tts.py OUT_DIR [ref.wav|-] [line indices...]"""
import sys, pathlib, difflib, re
import torch, torchaudio, librosa
from chatterbox.mtl_tts import ChatterboxMultilingualTTS
from faster_whisper import WhisperModel

D = pathlib.Path(__file__).parent
out = pathlib.Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
ref = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] != "-" else None
lines = (D / "narration.txt").read_text(encoding="utf-8").strip().split("\n")
pick = [int(i) for i in sys.argv[3:]] or range(len(lines))
# per-line delivery: (exaggeration, cfg_weight). Higher exaggeration = more emotion, lower cfg = slower, more deliberate.
style = {0: (.5, .5), 1: (.6, .5), 2: (.7, .45), 3: (.65, .45), 4: (.7, .4), 5: (.55, .45), 6: (.7, .4),
         7: (.5, .5), 8: (.5, .5), 9: (.6, .45), 10: (.6, .45), 11: (.65, .45), 12: (.7, .4), 13: (.75, .4)}
norm = lambda s: re.sub(r"[^a-zçğıöşüâî ]", "", s.lower().replace("İ", "i").replace("I", "ı"))
torch.set_num_threads(8)
m = ChatterboxMultilingualTTS.from_pretrained(device="cpu")
asr = WhisperModel("small", device="cpu", compute_type="int8")
for i in pick:
    ex, cfg = style.get(i, (.6, .45))
    best = None
    for attempt in range(4):
        torch.manual_seed(1000 + i + 97 * attempt)
        wav = m.generate(lines[i], language_id="tr", audio_prompt_path=ref, exaggeration=ex - .05 * attempt,
                         cfg_weight=cfg, temperature=.7)
        y = librosa.resample(wav.squeeze(0).numpy(), orig_sr=m.sr, target_sr=16000)
        heard = " ".join(s.text for s in asr.transcribe(y, language="tr", beam_size=5)[0])
        score = difflib.SequenceMatcher(None, norm(lines[i]), norm(heard)).ratio()
        print(i, attempt, f"{score:.2f}", heard.strip(), flush=True)
        if best is None or score > best[0]:
            best = (score, wav)
        if score >= .93:
            break
    torchaudio.save(str(out / f"{i:02d}.wav"), best[1], m.sr)
    print("saved", i, f"{best[0]:.2f}", best[1].shape[-1] / m.sr, flush=True)
