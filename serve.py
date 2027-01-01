"""Web chat server for Bro: GET / (UI), POST /chat {"message": "..."}.

On boot it downloads the live checkpoint from the repo's `training` release
(public, no token needed). If that is unavailable it serves a fresh model.
"""
import gc
import json
import os
import re
import sys
import time
import urllib.request

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "src"))

from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np

from bro.agent import ask
from bro.network import Transformer
from bro.tokenizer import CharTokenizer

REPO = os.environ.get("BRO_REPO", "aleksanderthegreatf/Bro")
CKPT = os.environ.get("CKPT", "checkpoints/bro_v1")
SERVE_CTX = int(os.environ.get("BRO_SERVE_CTX", "256"))


def download_live_checkpoint():
    """Fetch bro_v1.json + bro_v1.part000 from the `training` release."""
    os.makedirs(os.path.dirname(CKPT) or ".", exist_ok=True)
    for name in ("bro_v1.json", "bro_v1.part000"):
        try:
            urllib.request.urlretrieve(
                f"https://github.com/{REPO}/releases/download/training/{name}",
                f"{CKPT}.{name.split('.', 1)[1]}")
        except Exception as exc:
            print(f"checkpoint download failed ({name}):", exc)
            return False
    return True


def load_model():
    if (os.path.exists(CKPT + ".json") and os.path.exists(CKPT + ".part000")) \
            or download_live_checkpoint():
        try:
            model, tok = Transformer.load(CKPT, context=min(SERVE_CTX, 512))
            gc.collect()
            print(f"loaded checkpoint from {CKPT} (context {model.config.context})")
            return model, tok
        except Exception as exc:
            print("checkpoint load failed:", exc)
    print("no checkpoint available - serving a fresh untrained model")
    from bro.tokenizer import CharTokenizer as CT
    tok = CT("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 "
             ".,!?;:'\"()-\n")
    from bro.network import Config, Transformer as T
    model = T(Config(vocab_size=len(tok), d_model=320, n_layers=8,
                     n_heads=8, context=min(SERVE_CTX, 512), use_pos=True),
              rng=np.random.default_rng(0))
    gc.collect()
    return model, tok


model, tok = load_model()

HISTORY_LIMIT = 100_000
MAX_BODY_BYTES = 1_048_576
PING_UA = re.compile(r"cron|uptime|monitor|ping|health", re.IGNORECASE)
MAX_REPLY_CHARS = int(os.environ.get("MAX_REPLY_CHARS", "50"))
REPLY_BUDGET_S = float(os.environ.get("REPLY_BUDGET_S", "18"))
_turns = []


def build_prompt(user_msg):
    _turns.append(f"Q: {user_msg}\nA: ")
    while sum(len(t) for t in _turns) > HISTORY_LIMIT and len(_turns) > 1:
        _turns.pop(0)
    return "".join(_turns[:-1])

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Bro - from-scratch AI</title>
<style>
*{box-sizing:border-box}
body{font-family:system-ui,-apple-system,sans-serif;background:#0b1120;color:#e2e8f0;
margin:0;display:flex;flex-direction:column;height:100vh}
header{background:#111a2e;border-bottom:1px solid #1e293b;padding:.9rem 1.2rem;
display:flex;align-items:center;gap:.8rem}
.avatar{width:42px;height:42px;border-radius:12px;background:linear-gradient(135deg,#2563eb,#7c3aed);
display:flex;align-items:center;justify-content:center;font-weight:700;font-size:1.2rem}
header h1{font-size:1.15rem;margin:0}
header p{margin:0;font-size:.8rem;color:#94a3b8}
#log{flex:1;overflow-y:auto;padding:1.2rem;display:flex;flex-direction:column;gap:.9rem}
.row{display:flex;gap:.6rem;align-items:flex-end;max-width:85%}
.row.you{align-self:flex-end;flex-direction:row-reverse}
.bubble{padding:.7rem 1rem;border-radius:16px;line-height:1.45;white-space:pre-wrap;
word-wrap:break-word;font-size:.95rem}
.row.you .bubble{background:#2563eb;border-bottom-right-radius:4px}
.row.bot .bubble{background:#1e293b;border-bottom-left-radius:4px}
.bub-avatar{width:30px;height:30px;border-radius:9px;font-size:.85rem;font-weight:700;
display:flex;align-items:center;justify-content:center;flex-shrink:0}
.row.bot .bub-avatar{background:#334155}
.row.you .bub-avatar{background:#1d4ed8}
.typing .bubble{display:flex;gap:5px;align-items:center;padding:.9rem 1rem}
.typing .dot{width:7px;height:7px;border-radius:50%;background:#64748b;
animation:blink 1.2s infinite}
.typing .dot:nth-child(2){animation-delay:.2s}
.typing .dot:nth-child(3){animation-delay:.4s}
@keyframes blink{0%,80%,100%{opacity:.25}40%{opacity:1}}
#chips{display:flex;gap:.5rem;flex-wrap:wrap;padding:0 1.2rem .6rem}
.chip{background:#16223a;border:1px solid #253352;color:#94a3b8;border-radius:999px;
padding:.4rem .8rem;font-size:.8rem;cursor:pointer}
.chip:hover{color:#e2e8f0;border-color:#3b82f6}
form{display:flex;gap:.6rem;padding:.9rem 1.2rem 1.1rem;background:#111a2e;
border-top:1px solid #1e293b}
input{flex:1;padding:.8rem 1rem;border-radius:12px;border:1px solid #253352;
background:#0b1120;color:#e2e8f0;font-size:1rem;outline:none}
input:focus{border-color:#3b82f6}
button{padding:.8rem 1.4rem;border:0;border-radius:12px;background:#2563eb;
color:#fff;font-size:1rem;cursor:pointer}
button:hover{background:#1d4ed8}
button:disabled{opacity:.45;cursor:default}
footer{text-align:center;font-size:.72rem;color:#475569;padding:.4rem}
@media(max-width:600px){.row{max-width:95%}}
</style></head><body>
<header>
  <div class="avatar">B</div>
  <div><h1>Bro</h1>
  <p>10M-param transformer built from scratch &middot; trained 24/7 to 1,000,000 steps &middot; searches the web</p></div>
</header>
<div id="log"></div>
<div id="chips">
  <button class="chip">Who wrote Hamlet?</button>
  <button class="chip">How tall is Mount Everest?</button>
  <button class="chip">Latest black hole news</button>
  <button class="chip">What is quantum computing?</button>
</div>
<form id="f"><input id="m" placeholder="Ask me anything..." autocomplete="off"
autofocus><button id="b">Send</button></form>
<footer>Answers start rough and improve as training progresses &middot; can search Wikipedia, Wikidata, YouTube, Phys.org and the web</footer>
<script>
const log=document.getElementById("log"),f=document.getElementById("f"),
m=document.getElementById("m"),b=document.getElementById("b"),
chips=document.getElementById("chips");
function add(text,cls,withAvatar){
  const row=document.createElement("div");row.className="row "+cls;
  if(withAvatar){const av=document.createElement("div");av.className="bub-avatar";
  av.textContent=cls==="you"?"You":"B";row.appendChild(av);}
  const d=document.createElement("div");d.className="bubble";d.textContent=text;
  row.appendChild(d);log.appendChild(row);log.scrollTop=log.scrollHeight;return d}
function thinking(){
  const row=document.createElement("div");row.className="row bot typing";
  const av=document.createElement("div");av.className="bub-avatar";av.textContent="B";
  const d=document.createElement("div");d.className="bubble";
  for(let i=0;i<3;i++){const dot=document.createElement("span");dot.className="dot";d.appendChild(dot);}
  row.appendChild(av);row.appendChild(d);log.appendChild(row);
  log.scrollTop=log.scrollHeight;return row}
async function send(q){
  if(!q||b.disabled)return;
  add(q,"you",true);m.value="";
  b.disabled=true;m.disabled=true;chips.style.display="none";
  const wait=thinking();
  try{const r=await fetch("/chat",{method:"POST",
  headers:{"Content-Type":"application/json"},
  body:JSON.stringify({message:q})});
  const j=await r.json();
  wait.remove();add(j.reply||j.error||"(empty response)","bot",true);}
  catch(err){wait.remove();add("Connection error: "+err,"bot",true);}
  b.disabled=false;m.disabled=false;m.focus();}
f.onsubmit=e=>{e.preventDefault();send(m.value.trim());};
document.querySelectorAll(".chip").forEach(c=>c.onclick=()=>send(c.textContent));
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json"):
        if isinstance(body, bytes):
            raw = body
        elif isinstance(body, str):
            raw = body.encode("utf-8")
        else:
            raw = json.dumps(body).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path == "/health" or PING_UA.search(self.headers.get("User-Agent", "")):
            return self._send(200, "ok", ctype="text/plain")
        if self.path == "/chat":
            return self._send(200, {"status": "ok", "agent": "bro"})
        self._send(200, PAGE, ctype="text/html; charset=utf-8")

    def do_POST(self):
        if self.path != "/chat":
            return self._send(404, {"error": "use POST /chat"})
        try:
            length = int(self.headers.get("Content-Length", 0))
            if length > MAX_BODY_BYTES:
                return self._send(413, {"error": "message too large"})
            message = json.loads(self.rfile.read(length)).get("message", "")
            message = str(message)
            reply = ask(model, tok, message, max_tool_calls=2,
                        max_new_chars=MAX_REPLY_CHARS,
                        deadline=time.time() + REPLY_BUDGET_S,
                        prior_turns=build_prompt(message))
            _turns.append(f"{reply}\n")
            self._send(200, {"reply": reply})
        except Exception as exc:
            self._send(500, {"error": str(exc)})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    print(f"Serving Bro on :{port}")
    HTTPServer(("0.0.0.0", port), Handler).serve_forever()
