"""
==============================================================
  BUILD INDEX — Hybride Image + Texte + Suppression de fond
  Sage X3 — Article Image Matcher v3
==============================================================

Nouveautés v3 :
  - Suppression du fond avec rembg (modèle u2net, ML-based)
  - Remplacement du fond par blanc pur (#FFFFFF)
  - Même prétraitement appliqué côté index ET côté requête
  - Pipeline : image → rembg → fond blanc → CLIP encode

Installation :
    pip install rembg[gpu] onnxruntime-gpu   (avec GPU)
    pip install rembg onnxruntime            (CPU seulement)

Usage :
    python build_index.py                    (chemins par défaut)
    python build_index.py --alpha 0.5        (équilibre image/texte)
    python build_index.py --no_sql           (sans SQL, images seules)
    python build_index.py --no_remove_bg     (désactiver rembg)
"""

import io
import json
import argparse
import numpy as np
from pathlib import Path
from tqdm import tqdm

import torch
import clip
import faiss
from PIL import Image

# ──────────────────────────────────────────────
# ⚙️  Configuration
# ──────────────────────────────────────────────
DEFAULT_IMAGES_DIR = r"C:\Users\h.elghalbzouri\Desktop\matching_image_using_vit-b\blobs_export"
DEFAULT_OUTPUT_DIR = r"C:\Users\h.elghalbzouri\Desktop\matching_image_using_vit-b\index_rembg"

SQL_SERVER   = "192.168.1.241\\ERPX3"
SQL_DATABASE = "x3"
SQL_USER     = "X3U"
SQL_PASSWORD = "SQL@2019"
SQL_DRIVER   = "ODBC Driver 17 for SQL Server"

CLIP_MODEL  = "ViT-B/32"
BATCH_SIZE  = 32          # réduit car rembg consomme de la RAM

# Pondération hybride dans l'INDEX (photos Sage X3)
# Avec fond blanc uniforme, on peut augmenter le poids image
ALPHA_IMAGE = 0.30        # 50% image propre + 50% texte

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}


# ══════════════════════════════════════════════
# 1. SUPPRESSION DE FOND — rembg
# ══════════════════════════════════════════════
_rembg_session = None  # session rembg chargée une seule fois

def get_rembg_session():
    """Charge la session rembg une seule fois (modèle u2net ~175 MB)."""
    global _rembg_session
    if _rembg_session is None:
        try:
            from rembg import new_session
            print("[INFO] Chargement du modèle rembg (u2net)...")
            _rembg_session = new_session("u2net")
            print("[OK] rembg prêt.")
        except ImportError:
            raise ImportError(
                "rembg non installé.\n"
                "Installez-le avec : pip install rembg onnxruntime\n"
                "Ou désactivez avec : --no_remove_bg"
            )
    return _rembg_session


def remove_background_white(img: Image.Image) -> Image.Image:
    """
    Supprime le fond d'une image avec rembg (modèle u2net)
    et remplace par un fond blanc pur.

    Pipeline :
        1. rembg → image RGBA (canal alpha = masque objet)
        2. Composition sur fond blanc RGB
        3. Crop autour de l'objet (sans espace vide)
        4. Letterbox carré 512×512 sur fond blanc

    Args:
        img : PIL Image RGB ou RGBA

    Returns:
        PIL Image RGB 512×512 — objet sur fond blanc
    """
    from rembg import remove as rembg_remove

    session = get_rembg_session()

    # Convertir en bytes PNG pour rembg
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)

    # Suppression du fond → RGBA
    result_bytes = rembg_remove(buf.getvalue(), session=session)
    rgba = Image.open(io.BytesIO(result_bytes)).convert("RGBA")

    # Composition sur fond blanc
    white_bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    white_bg.paste(rgba, mask=rgba.split()[3])   # canal alpha comme masque
    rgb = white_bg.convert("RGB")

    # Crop autour de l'objet (enlever les marges blanches inutiles)
    rgb = _autocrop_white(rgb)

    # Letterbox carré 512×512 sur fond blanc
    rgb = _letterbox(rgb, size=512)

    return rgb


def _autocrop_white(img: Image.Image, threshold: int = 240) -> Image.Image:
    """
    Coupe les marges blanches autour de l'objet.
    Garde l'objet avec une marge de 5%.
    """
    import numpy as np
    arr = np.array(img)

    # Masque des pixels non-blancs
    non_white = np.any(arr < threshold, axis=2)

    rows = np.any(non_white, axis=1)
    cols = np.any(non_white, axis=0)

    if not rows.any():
        return img  # image entièrement blanche → retourner telle quelle

    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]

    # Ajouter marge de 5%
    h, w = arr.shape[:2]
    margin_r = max(int((rmax - rmin) * 0.05), 4)
    margin_c = max(int((cmax - cmin) * 0.05), 4)

    rmin = max(0, rmin - margin_r)
    rmax = min(h - 1, rmax + margin_r)
    cmin = max(0, cmin - margin_c)
    cmax = min(w - 1, cmax + margin_c)

    return img.crop((cmin, rmin, cmax + 1, rmax + 1))


def _letterbox(img: Image.Image, size: int = 512) -> Image.Image:
    """
    Redimensionne en gardant le ratio, centre sur fond blanc carré.
    """
    img.thumbnail((size, size), Image.LANCZOS)
    canvas = Image.new("RGB", (size, size), (255, 255, 255))
    x = (size - img.width)  // 2
    y = (size - img.height) // 2
    canvas.paste(img, (x, y))
    return canvas


# ══════════════════════════════════════════════
# 2. SQL SERVER — Métadonnées Sage X3
# ══════════════════════════════════════════════
def get_sql_connection():
    try:
        import pyodbc
    except ImportError:
        raise ImportError("Installez pyodbc : pip install pyodbc")
    conn_str = (
        f"DRIVER={{{SQL_DRIVER}}};"
        f"SERVER={SQL_SERVER};"
        f"DATABASE={SQL_DATABASE};"
        f"UID={SQL_USER};"
        f"PWD={SQL_PASSWORD};"
        "TrustServerCertificate=yes;"
    )
    return pyodbc.connect(conn_str)


def fetch_article_metadata(codes: list) -> dict:
    """Récupère désignation, marque, famille, catégorie depuis ITMMASTER."""
    if not codes:
        return {}
    print(f"[INFO] Récupération SQL pour {len(codes)} articles...")
    conn   = get_sql_connection()
    cursor = conn.cursor()
    meta   = {}

    for i in range(0, len(codes), 900):
        batch = codes[i:i + 900]
        ph    = ",".join(["?"] * len(batch))
        cursor.execute(f"""
            SELECT ART.ITMREF_0, ART.ITMDES1_0, ART.XMARQ_0,
                   ART.TSICOD_0, ART.TCLCOD_0
            FROM BASE1.ITMMASTER ART
            WHERE ART.ITMREF_0 IN ({ph}) AND ART.ITMSTA_0 = 1
        """, batch)
        for row in cursor.fetchall():
            meta[row[0].strip()] = {
                "designation": (row[1] or "").strip(),
                "marque":      (row[2] or "").strip(),
                "famille":     (row[3] or "").strip(),
                "categorie":   (row[4] or "").strip(),
            }

    conn.close()
    print(f"[OK] {len(meta)} articles récupérés depuis SQL Server.")
    return meta


# ══════════════════════════════════════════════
# 3. PROMPT TEXTE CLIP
# ══════════════════════════════════════════════

# Mots visuels par type de produit pour enrichir le prompt CLIP
VISUAL_HINTS = {
    ("PC PORTABLE", "LAPTOP", "NOTEBOOK", "CHROMEBOOK"):
        "laptop computer portable notebook keyboard screen",
    ("PC BUREAU",   "DESKTOP", "TOUR", "MINI PC"):
        "desktop computer tower unit",
    ("ECRAN",       "MONITEUR", "MONITOR"):
        "computer monitor screen display",
    ("IMPRIMANTE",  "PRINTER", "LASER", "JET D'ENCRE"):
        "printer laser inkjet office",
    ("NVR",         "DVR", "ENREGISTREUR"):
        "network video recorder NVR surveillance",
    ("CAMERA",      "CAMARA", "IP CAM"):
        "surveillance camera IP dome bullet",
    ("SWITCH",      "COMMUTATEUR"):
        "network switch ethernet ports rack",
    ("ROUTEUR",     "ROUTER"):
        "network router wifi antenna",
    ("ONDULEUR",    "UPS"):
        "UPS power supply battery backup",
    ("CLAVIER",     "KEYBOARD"):
        "keyboard azerty qwerty usb",
    ("SOURIS",      "MOUSE"):
        "computer mouse optical wireless",
    ("DISQUE",      "SSD", "HDD", "STOCKAGE"):
        "hard disk drive storage SSD HDD",
    ("TABLETTE",    "TABLET", "IPAD"):
        "tablet computer touchscreen",
}


def build_text_prompt(meta: dict) -> str:
    """
    Construit un prompt texte CLIP descriptif.

    Exemple :
        meta = {designation: "NVR 16 PORTS POE 4K", marque: "HIKVISION"}
        → "HIKVISION NVR 16 PORTS POE 4K network video recorder NVR surveillance"
    """
    desig  = (meta.get("designation") or "").strip()
    marque = (meta.get("marque")      or "").strip()

    # Détection du type visuel
    hint = ""
    desig_up = desig.upper()
    for keywords, visual in VISUAL_HINTS.items():
        if any(kw in desig_up for kw in keywords):
            hint = visual
            break

    parts = []
    if marque:
        parts.append(marque)
    if desig:
        parts.append(desig)
    if hint:
        parts.append(hint)

    return " ".join(parts).strip()[:200] or "product article"


# ══════════════════════════════════════════════
# 4. DÉCOUVERTE DES ARTICLES
# ══════════════════════════════════════════════
def discover_articles(images_dir: Path) -> list:
    articles = []
    for folder in sorted(images_dir.iterdir()):
        if not folder.is_dir():
            continue
        code = folder.name.strip()
        for file in folder.iterdir():
            if file.suffix.lower() in SUPPORTED_EXTENSIONS:
                articles.append({"code": code, "image_path": str(file)})
                break
    print(f"[INFO] {len(articles)} articles trouvés.")
    return articles


# ══════════════════════════════════════════════
# 5. GÉNÉRATION EMBEDDINGS HYBRIDES
# ══════════════════════════════════════════════
def generate_hybrid_embeddings(
    articles:   list,
    metadata:   dict,
    model,
    preprocess,
    device:     str,
    alpha:      float = ALPHA_IMAGE,
    use_sql:    bool  = True,
    remove_bg:  bool  = True,
) -> np.ndarray:
    """
    Pour chaque article :
        1. Charge l'image depuis le disque
        2. Supprime le fond → fond blanc (si remove_bg=True)
        3. Encode avec CLIP (image)
        4. Encode le prompt texte avec CLIP (texte)
        5. Fusionne : hybrid = α × img_emb + (1-α) × txt_emb
        6. Renormalise L2

    Enrichit aussi chaque article avec ses métadonnées pour metadata.json.
    """
    all_embeddings = []
    failed         = []
    bg_ok          = 0
    bg_fail        = 0

    for i in tqdm(range(0, len(articles), BATCH_SIZE), desc="Embeddings hybrides"):
        batch        = articles[i:i + BATCH_SIZE]
        img_tensors  = []
        text_prompts = []

        for art in batch:
            # ── Chargement + suppression fond ──
            try:
                img = Image.open(art["image_path"]).convert("RGB")

                if remove_bg:
                    try:
                        img = remove_background_white(img)
                        bg_ok += 1
                    except Exception as e_bg:
                        # Fallback : fond blanc simple via letterbox
                        img = _letterbox(img, size=512)
                        bg_fail += 1

                img_tensors.append(preprocess(img))

            except Exception as e:
                print(f"\n[WARN] Image illisible : {art['image_path']} ({e})")
                failed.append(art["code"])
                img_tensors.append(torch.zeros(3, 224, 224))

            # ── Prompt texte ──
            meta = metadata.get(art["code"], {}) if use_sql else {}
            prompt = build_text_prompt(meta) if use_sql else "product article"
            text_prompts.append(prompt)

            # Enrichir l'article avec ses métadonnées (pour metadata.json)
            art["designation"] = meta.get("designation", "")
            art["marque"]      = meta.get("marque", "")
            art["famille"]     = meta.get("famille", "")
            art["categorie"]   = meta.get("categorie", "")
            art["text_prompt"] = prompt

        # ── Encodage CLIP ──
        img_batch = torch.stack(img_tensors).to(device)
        txt_batch = clip.tokenize(text_prompts, truncate=True).to(device)

        with torch.no_grad():
            img_emb = model.encode_image(img_batch).float()
            img_emb = img_emb / img_emb.norm(dim=-1, keepdim=True)

            txt_emb = model.encode_text(txt_batch).float()
            txt_emb = txt_emb / txt_emb.norm(dim=-1, keepdim=True)

            # Fusion + renormalisation
            hybrid = alpha * img_emb + (1.0 - alpha) * txt_emb
            hybrid = hybrid / hybrid.norm(dim=-1, keepdim=True)

        all_embeddings.append(hybrid.cpu().numpy().astype("float32"))

    # Rapport
    if remove_bg:
        print(f"\n[INFO] Suppression fond : {bg_ok} succès, {bg_fail} fallbacks.")
    if failed:
        print(f"[WARN] {len(failed)} images non lues : {failed[:5]}")

    embeddings = np.vstack(all_embeddings)
    print(f"[OK] {embeddings.shape[0]} embeddings (dim={embeddings.shape[1]}).")
    return embeddings


# ══════════════════════════════════════════════
# 6. FAISS
# ══════════════════════════════════════════════
def build_faiss_index(embeddings: np.ndarray, use_gpu: bool = False) -> faiss.Index:
    dim, n = embeddings.shape[1], embeddings.shape[0]

    if n < 10_000:
        index = faiss.IndexFlatIP(dim)
    else:
        nlist     = min(int(np.sqrt(n)), 256)
        quantizer = faiss.IndexFlatIP(dim)
        index     = faiss.IndexIVFFlat(quantizer, dim, nlist, faiss.METRIC_INNER_PRODUCT)
        index.train(embeddings)

    if use_gpu and faiss.get_num_gpus() > 0:
        index = faiss.index_cpu_to_gpu(faiss.StandardGpuResources(), 0, index)

    index.add(embeddings)
    print(f"[OK] FAISS : {index.ntotal} vecteurs indexés.")
    return index


def save_index(index, articles: list, output_dir: Path, alpha: float, remove_bg: bool):
    output_dir.mkdir(parents=True, exist_ok=True)
    faiss_path = output_dir / "articles.index"

    cpu_idx = faiss.index_gpu_to_cpu(index) if hasattr(index, "index") else index
    faiss.write_index(cpu_idx, str(faiss_path))

    meta = {
        "articles":   articles,
        "model":      CLIP_MODEL,
        "alpha":      alpha,
        "total":      len(articles),
        "hybrid":     True,
        "remove_bg":  remove_bg,
        "with_meta":  sum(1 for a in articles if a.get("designation")),
    }
    with open(output_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    size_mb = faiss_path.stat().st_size / 1024 / 1024
    print(f"\n[OK] Index sauvegardé → {output_dir}")
    print(f"     ├── articles.index  ({size_mb:.1f} MB)")
    print(f"     └── metadata.json   ({len(articles)} articles)")
    print(f"          alpha image={alpha} | texte={round(1-alpha, 2)}")
    print(f"          suppression fond = {remove_bg}")


# ══════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images_dir",   default=DEFAULT_IMAGES_DIR)
    parser.add_argument("--output_dir",   default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--alpha",        type=float, default=ALPHA_IMAGE,
                        help="Poids image [0-1] (défaut 0.5)")
    parser.add_argument("--no_sql",       action="store_true")
    parser.add_argument("--no_remove_bg", action="store_true",
                        help="Désactiver rembg (plus rapide, moins précis)")
    parser.add_argument("--gpu",          action="store_true")
    args = parser.parse_args()

    images_dir = Path(args.images_dir)
    output_dir = Path(args.output_dir)
    remove_bg  = not args.no_remove_bg
    use_sql    = not args.no_sql

    print("=" * 62)
    print("  BUILD INDEX v3 — Image + Texte + Suppression fond")
    print("=" * 62)
    print(f"  Images      : {images_dir}")
    print(f"  Output      : {output_dir}")
    print(f"  Alpha       : {args.alpha} image / {round(1-args.alpha,2)} texte")
    print(f"  SQL         : {'oui' if use_sql else 'non'}")
    print(f"  Fond blanc  : {'rembg (u2net)' if remove_bg else 'non'}")
    print("=" * 62)

    if not images_dir.exists():
        print(f"[ERREUR] Dossier introuvable : {images_dir}")
        return

    device   = "cuda" if (args.gpu and torch.cuda.is_available()) else "cpu"
    print(f"[INFO] Device : {device}\n")

    articles = discover_articles(images_dir)
    if not articles:
        print("[ERREUR] Aucun article trouvé.")
        return

    # Métadonnées SQL
    metadata = {}
    if use_sql:
        try:
            metadata = fetch_article_metadata([a["code"] for a in articles])
        except Exception as e:
            print(f"[WARN] SQL indisponible ({e}). Mode sans texte.")
            use_sql = False

    # Charger rembg en avance (évite le délai au premier batch)
    if remove_bg:
        get_rembg_session()

    # Charger CLIP
    print(f"\n[INFO] Chargement CLIP ({CLIP_MODEL}) sur {device}...")
    model, preprocess = clip.load(CLIP_MODEL, device=device)
    model.eval()

    embeddings = generate_hybrid_embeddings(
        articles, metadata, model, preprocess,
        device, args.alpha, use_sql, remove_bg
    )
    index = build_faiss_index(embeddings, use_gpu=args.gpu)
    save_index(index, articles, output_dir, args.alpha, remove_bg)

    print(f"\n✅ Indexation terminée — {len(articles)} articles\n")


if __name__ == "__main__":
    main()