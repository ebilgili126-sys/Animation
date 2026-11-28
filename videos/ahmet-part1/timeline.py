"""Builds timeline.json / timeline.js from the narration clips in vo/."""
import json, subprocess, pathlib

D = pathlib.Path(__file__).parent
VO = "vo2"  # Chatterbox narration (vo/ holds the older Piper take)
texts = (D / "narration.txt").read_text(encoding="utf-8").strip().split("\n")
# pause before each line (seconds): leaves room for thunder, the bus, transitions
gaps = [1.2, 0.6, 1.8, 0.8, 0.5, 1.4, 0.9, 1.6, 0.8, 0.7, 1.6, 0.8, 1.0, 1.2]

def dur(p):
    return float(subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(p)]))

lines, t = [], 0.0
for i, txt in enumerate(texts):
    t += gaps[i]
    d = dur(D / VO / f"{i:02d}.wav")
    lines.append({"s": round(t, 3), "e": round(t + d, 3), "text": txt})
    t += d

L = lines
k = {
    "darkStart": L[1]["s"] + 2.0, "darkEnd": L[1]["e"] + 0.3,
    "thunder1": L[1]["e"] + 0.25, "rainStart": L[1]["e"] + 0.5,
    "runStart": L[3]["s"] - 0.4, "thunder2": L[3]["s"] + 3.0,
    "doorClose": L[4]["s"] + 0.3, "busGo": L[4]["s"] + 0.9, "arrive": L[4]["s"] + 1.9,
    "glitchStart": L[6]["s"] + 0.3, "glitchEnd": L[7]["s"] - 0.6,
    "fbStart": L[7]["s"] - 0.5, "noteClose": L[8]["s"] - 0.4, "fbEnd": L[10]["s"] - 0.6,
    "thunder3": L[10]["s"] + 0.3,
    "snowStart": L[11]["s"] + 0.8, "rainEnd": L[11]["s"] + 3.0,
    "noteFall": L[12]["s"] + 0.2, "noteLand": L[12]["e"] + 0.6,
    "crouch": L[13]["s"], "pick": L[13]["s"] + 1.0, "stand": L[13]["s"] + 1.9,
    "unfold": L[13]["s"] + 2.5,
}
k["freeze"] = L[13]["e"] + 0.25
k["end"] = k["freeze"] + 4.5
k = {a: round(b, 3) for a, b in k.items()}
tl = {"lines": lines, "k": k}
(D / "timeline.json").write_text(json.dumps(tl, ensure_ascii=False, indent=1), encoding="utf-8")
(D / "timeline.js").write_text("window.TL=" + json.dumps(tl, ensure_ascii=False) + ";", encoding="utf-8")
print("total", k["end"])
