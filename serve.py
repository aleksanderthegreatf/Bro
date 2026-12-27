"""Web chat server for Bro: GET / (UI), POST /chat {"message": "..."}.

On boot it downloads the live checkpoint from the repo's `training` release
(public, no token needed). If that is unavailable it serves a fresh model.
"""
import json
import os
import sys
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
            model, tok = Transformer.load(CKPT)
            print(f"loaded checkpoint from {CKPT}")
            return model, tok
        except Exception as exc:
            print("checkpoint load failed:", exc)
    print("no checkpoint available - serving a fresh untrained model")
    from bro.tokenizer import CharTokenizer as CT
    tok = CT("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 "
             ".,!?;:'\"()-\n")
    from bro.network import Config, Transformer as T
    model = T(Config(vocab_size=len(tok), d_model=320, n_layers=8,
                     n_heads=8, context=512, use_pos=True),
              rng=np.random.default_rng(0))
    return model, tok


model, tok = load_model()

HISTORY_LIMIT = 100_000
MAX_BODY_BYTES = 1_048_576
MAX_REPLY_CHARS = int(os.environ.get("MAX_REPLY_CHARS", "140"))
_turns = []


def build_prompt(user_msg):
    _turns.append(f"Q: {user_msg}\nA: ")
    while sum(len(t) for t in _turns) > HISTORY_LIMIT and len(_turns) > 1:
        _turns.pop(0)
    return "".join(_turns[:-1])

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Bro</title>
<style>
body{font-family:system-ui,sans-serif;background:#0f172a;color:#e2e8f0;
margin:0;display:flex;flex-direction:column;height:100vh}
h1{font-size:1.1rem;padding:1rem;margin:0;background:#1e293b}
#log{flex:1;overflow-y:auto;padding:1rem}
.msg{margin:.5rem 0;padding:.6rem 1rem;border-radius:10px;max-width:80%}
.you{background:#2563eb;margin-left:auto}
.bot{background:#334155}
form{display:flex;gap:.5rem;padding:1rem;background:#1e293b}
input{flex:1;padding:.7rem;border-radius:8px;border:0;background:#0f172a;
color:#e2e8f0;font-size:1rem}
button{padding:.7rem 1.2rem;border:0;border-radius:8px;background:#2563eb;
color:#fff;font-size:1rem;cursor:pointer}
button:disabled{opacity:.5}
</style></head><body>
<h1>Bro - 10M-param numpy transformer, trained 24/7 to 1M steps</h1>
<div id="log"></div>
<form id="f"><input id="m" placeholder="Ask me something..." autocomplete="off"
autofocus><button id="b">Send</button></form>
<script>
const log=document.getElementById("log"),f=document.getElementById("f"),
m=document.getElementById("m"),b=document.getElementById("b");
function add(t,cls){const d=document.createElement("div");d.className="msg "+cls;
d.textContent=t;log.appendChild(d);log.scrollTop=log.scrollHeight;return d}
f.onsubmit=async e=>{e.preventDefault();const q=m.value.trim();if(!q)return;
add(q,"you");m.value="";b.disabled=true;
const wait=add("Thinking...","bot");
try{const r=await fetch("/chat",{method:"POST",
headers:{"Content-Type":"application/json"},
body:JSON.stringify({message:q})});
const j=await r.json();wait.textContent=j.reply||j.error||"(empty response)";}
catch(err){wait.textContent="Connection error: "+err;}
b.disabled=false;m.focus();};
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json"):
        raw = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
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
                        prior_turns=build_prompt(message))
            _turns.append(f"{reply}\n")
            self._send(200, {"reply": reply})
        except Exception as exc:
            self._send(500, {"error": str(exc)})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    print(f"Serving Bro on :{port}")
    HTTPServer(("0.0.0.0", port), Handler).serve_forever()
