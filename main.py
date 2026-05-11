"""
==============================================================
  APPLICATION PRINCIPALE — FastAPI + Interface Web
  Article Image Matcher Trimodal — Sage X3
  Briqueterie JBEL ANNOUR
==============================================================

Démarrage :
    pip install fastapi uvicorn python-multipart
    uvicorn main:app --host 0.0.0.0 --port 8000 --reload

Puis ouvrir : http://localhost:8000
"""

import io
import os
import time
import tempfile
import base64
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, File, UploadFile, HTTPException, Query, Form
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

try:
    from search import ArticleMatcher
    MATCHER_AVAILABLE = True
except ImportError:
    MATCHER_AVAILABLE = False
    print("[WARN] search.py introuvable — mode démo actif")


# ──────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────
INDEX_DIR   = r"C:\Users\h.elghalbzouri\Desktop\matching_image_using_vit-b\index2"
IMAGES_ROOT = r"C:\Users\h.elghalbzouri\Desktop\matching_image_using_vit-b\blobs_export"

app = FastAPI(
    title="Article Image Matcher — Trimodal",
    version="3.1.0",
    description="Matching Image + Désignation + Marque pour articles Sage X3 — Poids optimisés (désig=55%, img=30%, marque=15%)"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR   = Path(__file__).parent
static_dir = BASE_DIR / "static"
if static_dir.exists():
    app.mount("/static", StaticFiles(directory=static_dir), name="static")

matcher: Optional[object] = None


# ──────────────────────────────────────────────
# Startup
# ──────────────────────────────────────────────
@app.on_event("startup")
async def startup_event():
    global matcher
    if MATCHER_AVAILABLE and Path(INDEX_DIR).exists():
        try:
            matcher = ArticleMatcher(index_dir=INDEX_DIR)
            print(f"[OK] Matcher chargé — {len(matcher.articles)} articles")
        except Exception as e:
            print(f"[WARN] Matcher non chargé : {e} → mode démo")
    else:
        print("[INFO] Index introuvable → mode démo")


# ──────────────────────────────────────────────
# Page principale
# ──────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
async def index():
    html_path = BASE_DIR / "templates" / "index.html"
    if not html_path.exists():
        return HTMLResponse(content=_fallback_html())
    return HTMLResponse(content=html_path.read_text(encoding="utf-8"))


# ──────────────────────────────────────────────
# Santé & Stats
# ──────────────────────────────────────────────
@app.get("/api/health")
async def health():
    return {
        "status":         "ok",
        "matcher_loaded": matcher is not None,
        "articles_count": len(matcher.articles) if matcher else 0,
        "hybrid_mode":    matcher.hybrid if matcher else False,
        "alpha":          matcher.alpha  if matcher else None,
        "demo_mode":      matcher is None,
        "version":        "3.0.0-trimodal",
    }


@app.get("/api/stats")
async def stats():
    if matcher is None:
        return {"demo_mode": True, "articles_count": 0}
    return {
        "demo_mode":      False,
        "articles_count": len(matcher.articles),
        "model":          "CLIP ViT-B/32",
        "hybrid":         matcher.hybrid,
        "alpha_image":    matcher.alpha,
        "alpha_text":     round(1 - matcher.alpha, 2),
        "index_dir":      INDEX_DIR,
        "search_modes":   ["image", "designation", "marque", "bimodal", "trimodal"],
    }


# ──────────────────────────────────────────────
# POST /api/match  — Matching trimodal principal
# ──────────────────────────────────────────────
@app.post("/api/match")
async def match_trimodal(
    file:        Optional[UploadFile] = File(default=None),
    designation: Optional[str]        = Form(default=None),
    marque:      Optional[str]        = Form(default=None),
    top_k:       int                  = Query(default=6, ge=1, le=20),
):
    """
    Matching trimodal : image + désignation + marque.

    Tous les champs sont optionnels — au moins un est requis.
    La pondération s'adapte automatiquement aux entrées fournies :

    - Image seule        → poids image = 1.0
    - Image + désig      → image 0.65, désig 0.35
    - Image + marque     → image 0.79, marque 0.21
    - Trimodal complet   → image 0.55, désig 0.30, marque 0.15
    - Désig + marque     → désig 0.67, marque 0.33
    - Désig seule        → désig = 1.0
    - Marque seule       → marque = 1.0

    Paramètres Form :
        file        : image fournisseur (multipart/form-data)
        designation : texte désignation (peut être partiel)
        marque      : texte marque (peut être partiel)

    Paramètres Query :
        top_k : nombre de résultats (1-20, défaut 6)

    Retourne pour chaque résultat :
        code, designation, marque, famille, categorie,
        score (fusionné), score_breakdown (par modalité),
        confidence, image_b64, query_mode
    """
    # Validation : au moins un champ
    has_file  = file is not None and file.filename
    has_desig = bool(designation and str(designation).strip())
    has_marq  = bool(marque and str(marque).strip())

    if not has_file and not has_desig and not has_marq:
        raise HTTPException(
            400,
            "Au moins un champ requis : image (file), designation ou marque."
        )

    start     = time.time()
    img       = None
    tmp_path  = None
    query_b64 = ""

    # Traitement image si fournie
    if has_file:
        if not file.content_type.startswith("image/"):
            raise HTTPException(400, "Le fichier doit être une image.")
        contents = await file.read()
        if len(contents) > 20 * 1024 * 1024:
            raise HTTPException(400, "Image trop volumineuse (max 20 MB).")
        try:
            img = Image.open(io.BytesIO(contents)).convert("RGB")
        except Exception:
            raise HTTPException(400, "Image corrompue ou format non supporté.")
        query_b64 = _pil_to_b64(img)
        tmp_path  = os.path.join(
            tempfile.gettempdir(),
            f"_query_{int(time.time() * 1000)}_{file.filename or 'upload.jpg'}"
        )
        img.save(tmp_path, format="JPEG", quality=95)

    # Matching
    try:
        if matcher is not None:
            raw_results = matcher.search(
                image_path  = tmp_path,
                designation = designation,
                marque      = marque,
                top_k       = top_k,
            )
            results = []
            for r in raw_results:
                img_b64 = _load_image_b64(r.get("image_path", ""))
                results.append({
                    "rank":            r["rank"],
                    "code":            r["code"],
                    "score":           round(r["score"], 4),
                    "score_breakdown": r.get("score_breakdown", {}),
                    "confidence":      r["confidence"],
                    "designation":     r.get("designation", ""),
                    "marque":          r.get("marque", ""),
                    "famille":         r.get("famille", ""),
                    "categorie":       r.get("categorie", ""),
                    "image_b64":       img_b64,
                    "image_path":      r.get("image_path", ""),
                    "query_mode":      r.get("query_mode", ""),
                })
        else:
            results = _demo_results(top_k)

    except Exception as e:
        raise HTTPException(500, f"Erreur matching : {e}")
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)

    elapsed = round((time.time() - start) * 1000, 1)

    # Détecter le mode réel utilisé
    mode_used = results[0]["query_mode"] if results else "unknown"

    return {
        "status":             "ok",
        "query_filename":     file.filename if has_file else None,
        "query_image_b64":    query_b64,
        "query_designation":  designation or "",
        "query_marque":       marque or "",
        "query_mode":         mode_used,
        "processing_time_ms": elapsed,
        "total_results":      len(results),
        "results":            results,
        "demo_mode":          matcher is None,
    }


# ──────────────────────────────────────────────
# POST /api/match/batch — Batch trimodal
# ──────────────────────────────────────────────
@app.post("/api/match/batch")
async def match_batch(
    files:        List[UploadFile]  = File(default=[]),
    designations: Optional[str]     = Form(default=None),
    marques:      Optional[str]     = Form(default=None),
    top_k:        int               = Query(default=1, ge=1, le=5),
):
    """
    Batch trimodal : plusieurs images avec listes désignations/marques optionnelles.

    Format :
        files        : liste de fichiers images
        designations : JSON array de strings (même ordre que files), ex: '["NVR","PC"]'
        marques      : JSON array de strings, ex: '["HIKVISION","DELL"]'
        top_k        : résultats par item (défaut 1)

    Si designations/marques sont absents, recherche image seule.
    """
    import json as _json

    if len(files) > 50:
        raise HTTPException(400, "Maximum 50 images par batch.")

    # Parser les listes JSON optionnelles
    desig_list: List[Optional[str]] = []
    marq_list:  List[Optional[str]] = []
    try:
        desig_list = _json.loads(designations) if designations else []
        marq_list  = _json.loads(marques)      if marques else []
    except Exception:
        pass

    batch_results = []
    total_start   = time.time()

    for i, file in enumerate(files):
        file_start = time.time()
        designation = desig_list[i] if i < len(desig_list) else None
        marque_item = marq_list[i]  if i < len(marq_list)  else None
        tmp_path    = None

        try:
            contents = await file.read()
            img      = Image.open(io.BytesIO(contents)).convert("RGB")
            tmp_path = os.path.join(
                tempfile.gettempdir(),
                f"_batch_{int(time.time() * 1000)}_{file.filename or 'img.jpg'}"
            )
            img.save(tmp_path, format="JPEG", quality=95)

            if matcher is not None:
                matches = matcher.search(
                    image_path  = tmp_path,
                    designation = designation,
                    marque      = marque_item,
                    top_k       = top_k,
                )
                for m in matches:
                    m["image_b64"] = _load_image_b64(m.get("image_path", ""))
            else:
                matches = _demo_results(top_k)

            batch_results.append({
                "filename":    file.filename,
                "designation": designation,
                "marque":      marque_item,
                "status":      "ok",
                "time_ms":     round((time.time() - file_start) * 1000, 1),
                "matches":     matches,
                "query_b64":   _pil_to_b64(img, max_size=200),
            })
        except Exception as e:
            batch_results.append({
                "filename": file.filename,
                "status":   f"erreur: {e}",
                "matches":  [],
            })
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.remove(tmp_path)

    return {
        "status":        "ok",
        "total_files":   len(files),
        "total_time_ms": round((time.time() - total_start) * 1000, 1),
        "results":       batch_results,
        "demo_mode":     matcher is None,
    }


# ──────────────────────────────────────────────
# Servir une image article
# ──────────────────────────────────────────────
@app.get("/api/image")
async def get_image(path: str):
    file_path = Path(path)
    if not file_path.exists():
        raise HTTPException(404, "Image introuvable.")
    try:
        file_path.resolve().relative_to(Path(IMAGES_ROOT).resolve())
    except ValueError:
        raise HTTPException(403, "Accès refusé.")
    return FileResponse(str(file_path))


# ──────────────────────────────────────────────
# Lookup article par code
# ──────────────────────────────────────────────
@app.get("/api/article/{code}")
async def get_article(code: str):
    if matcher is None:
        raise HTTPException(503, "Matcher non chargé.")
    article = next((a for a in matcher.articles if a["code"] == code), None)
    if not article:
        raise HTTPException(404, f"Code '{code}' non trouvé.")
    return {**article, "image_b64": _load_image_b64(article.get("image_path", ""))}


# ──────────────────────────────────────────────
# Helpers internes
# ──────────────────────────────────────────────
def _pil_to_b64(img: Image.Image, max_size: int = 400) -> str:
    img = img.copy()
    img.thumbnail((max_size, max_size), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode()


def _load_image_b64(image_path: str, max_size: int = 300) -> str:
    if not image_path:
        return ""
    try:
        img = Image.open(image_path).convert("RGB")
        return _pil_to_b64(img, max_size)
    except Exception:
        return ""


def _demo_results(top_k: int) -> list:
    demo = [
        ("A15658",   0.9412, "Très élevée ✅", "NVR 16 PORTS POE 4K",    "HIKVISION", "44",    "trimodal"),
        ("A15421",   0.8891, "Élevée ✅",      "NVR 8 PORTS POE 4K",     "HIKVISION", "44",    "trimodal"),
        ("REF-1099", 0.7654, "Moyenne ⚠️",    "PC PORTABLE CORE I5",    "DELL",      "F0004", "trimodal"),
        ("ART-0812", 0.7102, "Moyenne ⚠️",    "PC PORTABLE CORE I7",    "HP",        "F0004", "trimodal"),
        ("REF-5501", 0.6543, "Faible ❌",      "SWITCH 24 PORTS POE",    "TP-LINK",   "44",    "trimodal"),
        ("ART-3344", 0.6011, "Faible ❌",      "SWITCH 48 PORTS MANAGE", "CISCO",     "44",    "trimodal"),
    ]
    results = []
    for i, (code, score, conf, desig, marque, famille, mode) in enumerate(demo[:top_k], start=1):
        results.append({
            "rank":            i,
            "code":            code,
            "score":           score,
            "score_breakdown": {"image": round(score - 0.02, 3),
                                "designation": round(score + 0.01, 3),
                                "marque": round(score + 0.03, 3)},
            "confidence":      conf,
            "designation":     desig,
            "marque":          marque,
            "famille":         famille,
            "categorie":       "",
            "image_b64":       "",
            "image_path":      "",
            "query_mode":      mode,
        })
    return results


def _fallback_html() -> str:
    return """<!DOCTYPE html>
<html lang="fr">
<head>
  <meta charset="UTF-8">
  <title>Article Image Matcher — Trimodal</title>
  <style>
    body { font-family: sans-serif; max-width: 660px; margin: 60px auto; color: #333; }
    h1   { color: #1a1a2e; }
    code { background: #f0f0f0; padding: 2px 8px; border-radius: 4px; font-size: 13px; }
    table { border-collapse: collapse; width: 100%; margin-top: 1em; }
    td, th { border: 1px solid #ddd; padding: 8px 12px; text-align: left; font-size: 13px; }
    th { background: #f5f5f5; }
  </style>
</head>
<body>
  <h1>Article Image Matcher v3 — Trimodal</h1>
  <p>Le fichier <code>templates/index.html</code> est introuvable.</p>
  <p>API disponible sur <a href="/docs">/docs</a> (Swagger UI).</p>
  <h2>Endpoints principaux</h2>
  <table>
    <tr><th>Méthode</th><th>URL</th><th>Description</th></tr>
    <tr><td>POST</td><td><code>/api/match</code></td>
        <td>Matching trimodal — champs Form : file, designation, marque</td></tr>
    <tr><td>POST</td><td><code>/api/match/batch</code></td>
        <td>Batch — plusieurs images + listes JSON désig/marque</td></tr>
    <tr><td>GET</td><td><code>/api/health</code></td><td>Statut serveur</td></tr>
    <tr><td>GET</td><td><code>/api/stats</code></td><td>Stats index</td></tr>
    <tr><td>GET</td><td><code>/api/article/{code}</code></td><td>Lookup par code</td></tr>
  </table>
  <h2>Exemple cURL — mode trimodal</h2>
  <pre><code>curl -X POST http://localhost:8000/api/match \\
  -F "file=@photo_nvr.jpg" \\
  -F "designation=NVR 16 PORTS POE 4K" \\
  -F "marque=HIKVISION" \\
  -F "top_k=5"</code></pre>
  <h2>Exemple cURL — désignation + marque (sans image)</h2>
  <pre><code>curl -X POST http://localhost:8000/api/match \\
  -F "designation=PC PORTABLE CORE I5" \\
  -F "marque=DELL"</code></pre>
</body>
</html>"""


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)