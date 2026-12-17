from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from .loader import load_pdf_bytes
from .llm import build_prompt, generate
from .store import Store

app = FastAPI(title="RAG Assistant")
store = Store()


class AskRequest(BaseModel):
    question: str = Field(min_length=2)
    k: int = Field(default=5, ge=1, le=20)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/upload")
def upload(file: UploadFile = File(...)):
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(422, "Sadece PDF dosyalari desteklenir")
    data = file.file.read()
    try:
        chunks = load_pdf_bytes(data, file.filename)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(422, f"PDF okunamadi: {exc}")
    if not chunks:
        raise HTTPException(422, "PDF'ten metin cikarilamadi (taranmis/gorsel PDF olabilir)")
    count = store.add_chunks(chunks)
    return {"source": file.filename, "chunks": count}


@app.get("/documents")
def documents():
    return store.list_documents()


@app.delete("/documents/{source}")
def delete_document(source: str):
    removed = store.delete_document(source)
    if not removed:
        raise HTTPException(404, "Dokuman bulunamadi")
    return {"deleted": source, "chunks": removed}


@app.post("/ask")
def ask(request: AskRequest):
    hits = store.query(request.question, k=request.k)
    if not hits:
        raise HTTPException(400, "Henuz dokuman yok, once PDF yukleyin.")
    answer = generate(build_prompt(request.question, [h["text"] for h in hits]))
    sources = [{"id": i + 1, **hit} for i, hit in enumerate(hits)]
    return {"answer": answer, "sources": sources}


HTML = """<!doctype html>
<html lang="tr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>RAG Assistant</title>
<style>
  :root { --bg:#0f172a; --card:#1e293b; --border:#334155; --text:#e2e8f0;
          --muted:#94a3b8; --accent:#38bdf8; --ok:#4ade80; --err:#f87171; }
  * { box-sizing: border-box; }
  body { margin:0; background:var(--bg); color:var(--text);
         font:15px/1.5 -apple-system, "Segoe UI", Roboto, sans-serif; }
  .wrap { max-width: 860px; margin: 0 auto; padding: 24px 16px 64px; }
  h1 { font-size: 22px; margin: 8px 0 20px; }
  .card { background:var(--card); border:1px solid var(--border);
          border-radius: 12px; padding: 16px; margin-bottom: 16px; }
  .card h2 { font-size: 15px; margin: 0 0 12px; color: var(--accent); }
  input[type=file], textarea { width:100%; background:#0b1220; color:var(--text);
          border:1px solid var(--border); border-radius:8px; padding:10px; font:inherit; }
  textarea { min-height: 72px; resize: vertical; }
  button { background:var(--accent); color:#082f49; border:0; border-radius:8px;
           padding:9px 16px; font-weight:600; cursor:pointer; margin-top:10px; }
  button:disabled { opacity:.5; cursor:default; }
  .msg { margin-top:10px; font-size:14px; }
  .msg.ok { color:var(--ok); } .msg.err { color:var(--err); }
  table { width:100%; border-collapse: collapse; font-size:14px; }
  th, td { text-align:left; padding:6px 8px; border-bottom:1px solid var(--border); }
  th { color:var(--muted); font-weight:500; }
  td button { margin:0; padding:4px 10px; font-size:12px; background:transparent;
              color:var(--err); border:1px solid var(--err); }
  #answer { white-space: pre-wrap; }
  .src { border:1px solid var(--border); border-radius:8px; padding:10px;
         margin-top:10px; font-size:13px; }
  .src .head { color:var(--accent); margin-bottom:6px; }
  .src .text { color:var(--muted); max-height:120px; overflow:auto; }
  .spin { display:inline-block; margin-left:8px; color:var(--muted); }
</style>
</head>
<body>
<div class="wrap">
  <h1>RAG Assistant</h1>

  <div class="card">
    <h2>PDF Yukle</h2>
    <input type="file" id="file" accept="application/pdf">
    <button id="uploadBtn">Yukle</button>
    <div class="msg" id="uploadMsg"></div>
  </div>

  <div class="card">
    <h2>Yuklu Dokumanlar</h2>
    <table>
      <thead><tr><th>Dosya</th><th>Sayfa</th><th>Chunk</th><th></th></tr></thead>
      <tbody id="docRows"></tbody>
    </table>
    <div class="msg" id="docMsg"></div>
  </div>

  <div class="card">
    <h2>Soru Sor</h2>
    <textarea id="question" placeholder="Dokumanlara dair sorunu yaz..."></textarea>
    <button id="askBtn">Sor</button>
    <span class="spin" id="spin"></span>
    <div class="msg err" id="askMsg"></div>
    <div id="answer"></div>
    <div id="sources"></div>
  </div>
</div>

<script>
const $ = (id) => document.getElementById(id);
const esc = (s) => s.replace(/[&<>"']/g, c =>
  ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));

async function loadDocs() {
  const docs = await fetch('/documents').then(r => r.json());
  $('docRows').innerHTML = docs.length ? docs.map(d =>
    `<tr><td>${esc(d.source)}</td><td>${d.pages}</td><td>${d.chunks}</td>
     <td><button onclick="delDoc('${esc(d.source)}')">Sil</button></td></tr>`
  ).join('') : '<tr><td colspan="4" style="color:var(--muted)">Henuz dokuman yok</td></tr>';
}

async function delDoc(source) {
  const r = await fetch('/documents/' + encodeURIComponent(source), {method: 'DELETE'});
  if (!r.ok) alert((await r.json()).detail);
  loadDocs();
}

$('uploadBtn').onclick = async () => {
  const f = $('file').files[0];
  if (!f) return;
  $('uploadBtn').disabled = true;
  $('uploadMsg').textContent = 'Yukleniyor ve indeksleniyor...';
  $('uploadMsg').className = 'msg';
  const form = new FormData();
  form.append('file', f);
  const r = await fetch('/upload', {method: 'POST', body: form});
  const body = await r.json();
  $('uploadMsg').textContent = r.ok
    ? `${body.source}: ${body.chunks} chunk indekslendi`
    : body.detail || 'Hata';
  $('uploadMsg').className = 'msg ' + (r.ok ? 'ok' : 'err');
  $('uploadBtn').disabled = false;
  if (r.ok) { $('file').value = ''; loadDocs(); }
};

$('askBtn').onclick = async () => {
  const q = $('question').value.trim();
  if (!q) return;
  $('askBtn').disabled = true;
  $('spin').textContent = 'Dusunuyor...';
  $('askMsg').textContent = '';
  $('answer').textContent = '';
  $('sources').innerHTML = '';
  try {
    const r = await fetch('/ask', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({question: q})
    });
    const body = await r.json();
    if (!r.ok) throw new Error(body.detail || 'Hata');
    $('answer').textContent = body.answer;
    $('sources').innerHTML = body.sources.map(s =>
      `<div class="src"><div class="head">[${s.id}] ${esc(s.source)} &middot; sayfa ${s.page}
        &middot; skor ${s.score.toFixed(3)}</div>
       <div class="text">${esc(s.text)}</div></div>`
    ).join('');
  } catch (e) {
    $('askMsg').textContent = e.message;
  } finally {
    $('askBtn').disabled = false;
    $('spin').textContent = '';
  }
};

loadDocs();
</script>
</body>
</html>"""


@app.get("/", response_class=HTMLResponse)
def index():
    return HTML
