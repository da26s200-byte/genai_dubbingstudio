"""Small demo server: type text, get Bodhan TTS audio and its clip length.

Run from the project root:  python -m uvicorn demo.tts_demo:app --port 8100
"""
import json
import sys
import time
import uuid
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))
import tts  # noqa: E402

app = FastAPI()

CLIPS_DIR = Path(__file__).resolve().parent / "clips"
CLIPS_DIR.mkdir(exist_ok=True)


class SpeakRequest(BaseModel):
    text: str
    lang: str = "hi"
    voice: str = "Kavya"
    style: str | None = None


@app.get("/options")
async def options():
    return tts.options()


@app.post("/speak")
def speak(req: SpeakRequest):
    text = req.text.strip()
    if not text:
        raise HTTPException(400, "Text is empty")
    if req.voice not in tts.ALL_VOICES:
        raise HTTPException(400, f"Unknown voice: {req.voice}")
    if req.style and req.style not in tts.STYLES:
        raise HTTPException(400, f"Unknown style: {req.style}")
    instructions = json.dumps({"lang": req.lang, **({"style": req.style} if req.style else {})})
    try:
        audio = tts._request(text, req.voice, instructions, tts.api_key("tts"))
    except Exception as exc:
        raise HTTPException(502, str(exc))
    clip_id = f"{int(time.time() * 1000)}-{uuid.uuid4().hex[:6]}"
    wav = CLIPS_DIR / f"{clip_id}.wav"
    wav.write_bytes(audio)
    meta = {
        "id": clip_id,
        "text": text,
        "lang": req.lang,
        "voice": req.voice,
        "style": req.style,
        "duration": tts._duration(wav),
        "created": time.time(),
    }
    wav.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False))
    return meta


@app.get("/history")
async def history():
    """Earlier clips, newest first."""
    clips = [json.loads(p.read_text()) for p in CLIPS_DIR.glob("*.json")]
    return sorted(clips, key=lambda c: c["created"], reverse=True)


@app.get("/clips/{clip_id}.wav")
async def clip(clip_id: str):
    path = CLIPS_DIR / f"{Path(clip_id).name}.wav"
    if not path.exists():
        raise HTTPException(404, "No such clip")
    return FileResponse(path, media_type="audio/wav")


PAGE = """<!doctype html>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Bodhan TTS demo</title>
<style>
  body { font-family: system-ui, sans-serif; max-width: 640px; margin: 2rem auto; padding: 0 1rem; }
  textarea { width: 100%; height: 8rem; font-size: 1rem; box-sizing: border-box; }
  .row { display: flex; gap: .5rem; margin: .75rem 0; flex-wrap: wrap; }
  select, button { font-size: 1rem; padding: .35rem .6rem; }
  audio { width: 100%; margin-top: 1rem; }
  #info { margin-top: .5rem; font-weight: 600; }
  .clip { border-top: 1px solid #ccc; padding: .6rem 0; }
  .clip small { color: #666; }
  #err { color: #b00020; }
  #count { color: #666; font-size: .85rem; }
</style>
<h1>Bodhan TTS demo</h1>
<textarea id="text" placeholder="Enter text"></textarea>
<div id="count">0 chars</div>
<div class="row">
  <select id="lang"></select>
  <select id="voice"></select>
  <select id="style"><option value="">neutral</option></select>
  <button id="go">Speak</button>
</div>
<div id="err"></div>
<audio id="player" controls hidden></audio>
<div id="info"></div>
<h2>Earlier clips</h2>
<div id="history"></div>
<script>
const $ = id => document.getElementById(id);
let opts;
function fillVoices() {
  const v = opts.voices[$("lang").value];
  $("voice").innerHTML = [...v.female, ...v.male].map(n => `<option>${n}</option>`).join("");
}
fetch("/options").then(r => r.json()).then(o => {
  opts = o;
  $("lang").innerHTML = Object.keys(o.voices).map(l => `<option ${l === o.fallback_lang ? "selected" : ""}>${l}</option>`).join("");
  $("style").innerHTML += o.styles.map(s => `<option>${s}</option>`).join("");
  fillVoices();
});
$("lang").onchange = fillVoices;
// characters as the server counts them (Python len of the trimmed text)
const chars = t => [...t.trim()].length;
$("text").oninput = () => { $("count").textContent = `${chars($("text").value)} chars`; };
const esc = t => t.replace(/[&<>"]/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));
function loadHistory() {
  fetch("/history").then(r => r.json()).then(clips => {
    $("history").innerHTML = clips.map(c => `<div class="clip">
      <div>${esc(c.text)}</div>
      <small>${c.lang} · ${c.voice}${c.style ? " · " + esc(c.style) : ""} · ${chars(c.text)} chars · ${c.duration == null ? "?" : c.duration.toFixed(2)} s · ${new Date(c.created * 1000).toLocaleString()}</small>
      <audio controls preload="none" src="/clips/${c.id}.wav"></audio></div>`).join("") || "<small>None yet.</small>";
  });
}
loadHistory();
$("go").onclick = async () => {
  $("err").textContent = ""; $("info").textContent = "Generating...";
  $("go").disabled = true;
  try {
    const res = await fetch("/speak", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({text: $("text").value, lang: $("lang").value, voice: $("voice").value, style: $("style").value || null}),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail);
    $("player").src = `/clips/${data.id}.wav`;
    $("player").hidden = false;
    $("player").play();
    $("info").textContent = data.duration == null ? "" : `Clip length: ${data.duration.toFixed(2)} s · ${chars(data.text)} chars`;
    loadHistory();
  } catch (e) {
    $("err").textContent = e.message; $("info").textContent = "";
  } finally {
    $("go").disabled = false;
  }
};
</script>
"""


@app.get("/", response_class=HTMLResponse)
async def index():
    return PAGE
