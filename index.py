"""
==============================================================
  PHASE 1 — BUILD INDEX : Indexation hybride Image + Texte
  Sage X3 — Briqueterie JBEL ANNOUR
==============================================================

Génère des embeddings CLIP hybrides (image + métadonnées texte)
et construit la base FAISS. Les métadonnées sont récupérées
directement depuis SQL Server via pyodbc.

Usage :
    python build_index.py                        (chemins par défaut)
    python build_index.py --images_dir ./dossier
    python build_index.py --alpha 0.6            (moins de texte)
    python build_index.py --no_sql               (images seules, sans SQL)
"""

import json
import argparse
import numpy as np
from pathlib import Path
from tqdm import tqdm

import torch
import clip
import faiss
from PIL import Image, ImageFilter, ImageOps

# ──────────────────────────────────────────────
# ⚙️  Configuration — modifier selon environnement
# ──────────────────────────────────────────────
DEFAULT_IMAGES_DIR = r"C:\Users\h.elghalbzouri\Desktop\matching_image_using_vit-b\blobs_export"
DEFAULT_OUTPUT_DIR = r"C:\Users\h.elghalbzouri\Desktop\matching_image_using_vit-b\index2"

# Connexion SQL Server (Sage X3)
SQL_SERVER   = "192.168.1.241\\ERPX3"   # <-- adapter
SQL_DATABASE = "x3"
SQL_USER     = "X3U"                    # <-- adapter
SQL_PASSWORD = "SQL@2019"               # <-- adapter
SQL_DRIVER   = "ODBC Driver 17 for SQL Server"

# Paramètres CLIP
CLIP_MODEL  = "ViT-B/32"
BATCH_SIZE  = 64

# ──────────────────────────────────────────────
# Poids de fusion Image vs Texte dans l'index
# ──────────────────────────────────────────────
# Problème constaté : les photos fournisseurs sont prises avec des
# backgrounds variables (étagères, sol, emballages) très différents
# des photos propres dans Sage X3.
# Solution : réduire le poids image et augmenter le poids texte.
#
#   Avant : image=70%, texte=30%  → trop sensible au fond/emballage
#   Après : image=30%, texte=70%  → désignation+marque dominent
#
# L'alpha ici s'applique à l'INDEX (photos Sage X3, propres).
# Les poids côté REQUÊTE sont gérés séparément dans search.py.
ALPHA_IMAGE = 0.30  # Poids de l'image dans le vecteur hybride indexé
                    # 0.30 = 30% image, 70% texte (désignation+marque+famille)
                    # Augmenter si les articles sont très visuellement distincts
                    # Diminuer encore si la désignation est toujours disponible

# ──────────────────────────────────────────────
# Prétraitement image — suppression du fond
# ──────────────────────────────────────────────
# Stratégie : avant l'encodage CLIP, on isole l'objet principal
# en supprimant le fond via détection de contours + crop adaptatif.
# Cela rend l'embedding beaucoup moins sensible au contexte visuel.
REMOVE_BACKGROUND = True   # Activer la suppression de fond
BG_MARGIN         = 0.05   # Marge autour de l'objet détecté (5% de la taille)
BG_PADDING_COLOR  = (255, 255, 255)  # Couleur de remplacement du fond (blanc)

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}


# ──────────────────────────────────────────────
# 1. Chargement SQL Server
# ──────────────────────────────────────────────
def get_sql_connection():
    """Crée et retourne une connexion pyodbc vers Sage X3."""
    try:
        import pyodbc
    except ImportError:
        raise ImportError("pyodbc non installé. Lancez : pip install pyodbc")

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
    """
    Récupère depuis ITMMASTER les métadonnées texte de chaque article.

    Retourne un dict :
    {
        "A15658": {
            "designation": "NVR 16 PORTS POE 4K",
            "marque":      "HIKVISION",
            "famille":     "44",
            "categorie":   "F0004"
        },
        ...
    }
    """
    if not codes:
        return {}

    print(f"[INFO] Récupération des métadonnées SQL pour {len(codes)} articles...")
    conn = get_sql_connection()
    cursor = conn.cursor()

    # Traitement par lots de 1000 (limite SQL IN clause)
    metadata = {}
    batch_size = 900
    for i in range(0, len(codes), batch_size):
        batch = codes[i:i + batch_size]
        placeholders = ",".join(["?" for _ in batch])
        query = f"""
            SELECT
                ART.ITMREF_0   AS code_article,
                ART.ITMDES1_0  AS designation,
                ART.XMARQ_0    AS marque,
                ART.TSICOD_0   AS famille,
                ART.TCLCOD_0   AS categorie
            FROM BASE1.ITMMASTER ART
            WHERE ART.ITMREF_0 IN ({placeholders})
              AND ART.ITMSTA_0 = 1
        """
        cursor.execute(query, batch)
        for row in cursor.fetchall():
            metadata[row[0].strip()] = {
                "designation": (row[1] or "").strip(),
                "marque":      (row[2] or "").strip(),
                "famille":     (row[3] or "").strip(),
                "categorie":   (row[4] or "").strip(),
            }

    conn.close()
    print(f"[OK] {len(metadata)} articles récupérés depuis SQL Server.")
    return metadata


# ──────────────────────────────────────────────
# 2. Construction du prompt texte pour CLIP
# ──────────────────────────────────────────────
def build_text_prompt(meta: dict) -> str:
    """
    Construit un prompt texte descriptif pour CLIP text encoder.

    Exemples de sortie :
        "NVR 16 PORTS POE 4K, marque HIKVISION, famille réseau vidéo"
        "PC PORTABLE CORE I5, marque DELL"
        "article"  (fallback si métadonnées vides)

    Note : CLIP tokenize est limité à 77 tokens — les prompts longs
    sont automatiquement tronqués via truncate=True.
    """
    parts = []

    if meta.get("designation"):
        parts.append(meta["designation"])

    if meta.get("marque") and meta["marque"].strip():
        parts.append(f"marque {meta['marque']}")

    if meta.get("famille") and meta["famille"].strip():
        parts.append(f"famille {meta['famille']}")

    if meta.get("categorie") and meta["categorie"].strip():
        parts.append(f"catégorie {meta['categorie']}")

    return ", ".join(parts) if parts else "article produit"


# ──────────────────────────────────────────────
# 2b. Prétraitement image — isolation de l'objet
# ──────────────────────────────────────────────
def preprocess_remove_background(img: Image.Image) -> Image.Image:
    """
    Isole l'objet principal d'une image en supprimant le fond variable.

    Problème : les photos fournisseurs sont prises sur des fonds
    changeants (étagères, sol béton, emballages carton) très différents
    des photos propres sur fond blanc/neutre dans Sage X3.
    Si on encode l'image brute, CLIP "voit" autant le fond que l'objet.

    Stratégie (sans ML, sans rembg, 100% PIL/numpy — aucune dépendance
    supplémentaire) :

    1. Conversion en niveaux de gris
    2. Détection des bords (filtre Laplacien) pour trouver les zones actives
    3. Seuillage pour créer un masque binaire objet/fond
    4. Calcul de la bounding box de l'objet (zone non-fond)
    5. Crop sur la bounding box + marge
    6. Redimensionnement carré sur fond blanc (224×224)

    Cette approche est robuste aux fonds clairs ET sombres car elle
    travaille sur les gradients (contours) plutôt que sur la couleur absolue.

    Retourne une PIL Image RGB 224×224 prête pour CLIP preprocess.
    """
    import numpy as _np

    TARGET = 224
    orig_w, orig_h = img.size

    # ── Étape 1 : détecter l'objet via carte de saillance ──
    # On combine : carte de bords (Laplacien) + écart par rapport
    # à la couleur dominante du bord de l'image (fond probable)
    gray = img.convert("L")

    # Filtre de détection de bords
    edges = gray.filter(ImageFilter.FIND_EDGES)
    edges_arr = _np.array(edges, dtype=_np.float32)

    # Couleur dominante du fond = médiane des 10px de bordure
    img_arr = _np.array(img.convert("RGB"), dtype=_np.float32)
    border_pixels = _np.concatenate([
        img_arr[:10, :].reshape(-1, 3),   # haut
        img_arr[-10:, :].reshape(-1, 3),  # bas
        img_arr[:, :10].reshape(-1, 3),   # gauche
        img_arr[:, -10:].reshape(-1, 3),  # droite
    ])
    bg_color = _np.median(border_pixels, axis=0)  # RGB médian du fond

    # Distance de chaque pixel à la couleur de fond
    dist_bg = _np.sqrt(_np.sum((img_arr - bg_color) ** 2, axis=2))
    # Normaliser
    dist_max = dist_bg.max()
    if dist_max > 0:
        dist_bg = dist_bg / dist_max

    # Combinaison : saillance = 60% distance couleur + 40% bords
    saliency = 0.6 * dist_bg + 0.4 * (edges_arr / (edges_arr.max() + 1e-6))

    # ── Étape 2 : seuillage adaptatif ──
    threshold = _np.percentile(saliency, 25)  # les 75% les plus saillants
    mask = (saliency > threshold).astype(_np.uint8)

    # Morphologie légère : combler les trous dans le masque
    try:
        from scipy.ndimage import binary_dilation, binary_erosion
        mask = binary_dilation(mask, iterations=4).astype(_np.uint8)
        mask = binary_erosion(mask,  iterations=2).astype(_np.uint8)
    except ImportError:
        pass  # scipy absent → masque brut, toujours fonctionnel

    # ── Étape 3 : bounding box de l'objet ──
    rows = _np.any(mask, axis=1)
    cols = _np.any(mask, axis=0)

    if not rows.any() or not cols.any():
        # Masque vide → retourner l'image entière redimensionnée
        return _center_crop_square(img, TARGET)

    r_min, r_max = _np.where(rows)[0][[0, -1]]
    c_min, c_max = _np.where(cols)[0][[0, -1]]

    # Ajouter marge
    margin_r = int((r_max - r_min) * BG_MARGIN)
    margin_c = int((c_max - c_min) * BG_MARGIN)
    r_min = max(0, r_min - margin_r)
    r_max = min(orig_h - 1, r_max + margin_r)
    c_min = max(0, c_min - margin_c)
    c_max = min(orig_w - 1, c_max + margin_c)

    # ── Étape 4 : crop + fond blanc ──
    cropped = img.crop((c_min, r_min, c_max + 1, r_max + 1))

    # ── Étape 5 : redim carré sur fond blanc ──
    result = _center_crop_square(cropped, TARGET)
    return result


def _center_crop_square(img: Image.Image, size: int) -> Image.Image:
    """Redimensionne une image en carré avec fond blanc (letterbox)."""
    img.thumbnail((size, size), Image.LANCZOS)
    canvas = Image.new("RGB", (size, size), BG_PADDING_COLOR)
    offset_x = (size - img.width)  // 2
    offset_y = (size - img.height) // 2
    canvas.paste(img, (offset_x, offset_y))
    return canvas


# ──────────────────────────────────────────────
# 3. Découverte des images sur disque
# ──────────────────────────────────────────────
def discover_articles(images_dir: Path) -> list:
    """
    Parcourt le dossier racine des images.
    Structure attendue :
        blobs_export/
            A15658/
                image.jpg     ← une seule image par article
            REF-001/
                photo.png
            ...

    Retourne une liste de dicts :
    [{"code": "A15658", "image_path": "...\\A15658\\image.jpg"}, ...]
    """
    articles = []
    for folder in sorted(images_dir.iterdir()):
        if not folder.is_dir():
            continue
        code = folder.name.strip()
        for file in folder.iterdir():
            if file.suffix.lower() in SUPPORTED_EXTENSIONS:
                articles.append({"code": code, "image_path": str(file)})
                break  # une seule image par article

    print(f"[INFO] {len(articles)} articles trouvés dans {images_dir}")
    return articles


# ──────────────────────────────────────────────
# 4. Génération des embeddings hybrides
# ──────────────────────────────────────────────
def load_clip_model(device: str):
    print(f"[INFO] Chargement CLIP ({CLIP_MODEL}) sur {device}...")
    model, preprocess = clip.load(CLIP_MODEL, device=device)
    model.eval()
    print(f"[OK] Modèle CLIP chargé.")
    return model, preprocess


def generate_hybrid_embeddings(
    articles:   list,
    metadata:   dict,
    model,
    preprocess,
    device:     str,
    alpha:      float = ALPHA_IMAGE,
    use_sql:    bool  = True,
    remove_bg:  bool  = REMOVE_BACKGROUND,
) -> np.ndarray:
    """
    Génère un vecteur hybride par article :
        hybrid = α × embed_image_clean + (1-α) × embed_texte
        hybrid = normalize(hybrid)

    Avec alpha=0.30 par défaut (30% image, 70% texte) pour compenser
    les fonds variables dans les photos fournisseurs.

    Si remove_bg=True, applique preprocess_remove_background() avant
    l'encodage CLIP pour isoler l'objet et ignorer le fond.

    Args:
        articles   : liste de {"code", "image_path", ...}
        metadata   : dict code → {designation, marque, famille, categorie}
        alpha      : poids de l'image [0.0 – 1.0]  (défaut 0.30)
        use_sql    : activer la fusion texte
        remove_bg  : appliquer la suppression de fond sur les images

    Returns:
        np.ndarray shape (N, 512) float32, vecteurs L2-normalisés
    """
    all_embeddings = []
    failed = []

    bg_removed_count = 0

    for i in tqdm(range(0, len(articles), BATCH_SIZE), desc="Embeddings hybrides"):
        batch = articles[i:i + BATCH_SIZE]
        img_tensors  = []
        text_prompts = []

        for art in batch:
            # --- Image avec prétraitement fond ---
            try:
                img = Image.open(art["image_path"]).convert("RGB")

                if remove_bg:
                    try:
                        img = preprocess_remove_background(img)
                        bg_removed_count += 1
                    except Exception as e_bg:
                        # Si le prétraitement échoue, utiliser l'image brute
                        pass  # img reste l'originale

                img_tensors.append(preprocess(img))
            except Exception as e:
                print(f"[WARN] Image illisible : {art['image_path']} ({e})")
                failed.append(art["code"])
                img_tensors.append(torch.zeros(3, 224, 224))

            # --- Texte ---
            if use_sql:
                meta = metadata.get(art["code"], {})
                text_prompts.append(build_text_prompt(meta))
            else:
                text_prompts.append("article produit")  # fallback neutre

        batch_img = torch.stack(img_tensors).to(device)
        batch_txt = clip.tokenize(text_prompts, truncate=True).to(device)

        with torch.no_grad():
            # Encodage image
            img_emb = model.encode_image(batch_img)
            img_emb = img_emb / img_emb.norm(dim=-1, keepdim=True)

            # Encodage texte
            txt_emb = model.encode_text(batch_txt)
            txt_emb = txt_emb / txt_emb.norm(dim=-1, keepdim=True)

            # Fusion pondérée + re-normalisation L2
            hybrid = alpha * img_emb + (1.0 - alpha) * txt_emb
            hybrid = hybrid / hybrid.norm(dim=-1, keepdim=True)

        all_embeddings.append(hybrid.cpu().numpy().astype("float32"))

        # Enrichir les articles avec les métadonnées (pour metadata.json)
        for art in batch:
            meta = metadata.get(art["code"], {})
            art.setdefault("designation", meta.get("designation", ""))
            art.setdefault("marque",      meta.get("marque", ""))
            art.setdefault("famille",     meta.get("famille", ""))
            art.setdefault("categorie",   meta.get("categorie", ""))

    if failed:
        print(f"[WARN] {len(failed)} images non lues : {failed[:5]}{'...' if len(failed) > 5 else ''}")

    if remove_bg:
        print(f"[INFO] Prétraitement fond appliqué sur {bg_removed_count}/{len(articles)} images.")

    embeddings = np.vstack(all_embeddings)
    print(f"[OK] {embeddings.shape[0]} embeddings hybrides générés (dim={embeddings.shape[1]}).")
    return embeddings


# ──────────────────────────────────────────────
# 5. Construction FAISS
# ──────────────────────────────────────────────
def build_faiss_index(embeddings: np.ndarray, use_gpu: bool = False) -> faiss.Index:
    dim = embeddings.shape[1]
    n   = embeddings.shape[0]

    if n < 10_000:
        print(f"[INFO] Index FAISS exact (IndexFlatIP) pour {n} articles...")
        index = faiss.IndexFlatIP(dim)
    else:
        print(f"[INFO] Index FAISS IVF pour {n} articles...")
        nlist     = min(int(np.sqrt(n)), 256)
        quantizer = faiss.IndexFlatIP(dim)
        index     = faiss.IndexIVFFlat(quantizer, dim, nlist, faiss.METRIC_INNER_PRODUCT)
        index.train(embeddings)

    if use_gpu and faiss.get_num_gpus() > 0:
        res   = faiss.StandardGpuResources()
        index = faiss.index_cpu_to_gpu(res, 0, index)

    index.add(embeddings)
    print(f"[OK] Index FAISS : {index.ntotal} vecteurs.")
    return index


# ──────────────────────────────────────────────
# 6. Sauvegarde
# ──────────────────────────────────────────────
def save_index(index, articles: list, output_dir: Path, alpha: float):
    output_dir.mkdir(parents=True, exist_ok=True)
    faiss_path = output_dir / "articles.index"

    # GPU → CPU avant écriture
    cpu_index = faiss.index_gpu_to_cpu(index) if hasattr(index, "index") else index
    faiss.write_index(cpu_index, str(faiss_path))

    metadata = {
        "articles":   articles,
        "model":      CLIP_MODEL,
        "alpha":      alpha,
        "total":      len(articles),
        "hybrid":     True,
        "remove_bg":  True,
        "weights": {
            "note":        "alpha=image dans index, texte=1-alpha. Côté requête : voir search.py W_IMAGE/W_DESIGNATION/W_MARQUE",
            "alpha_image": alpha,
            "alpha_text":  round(1.0 - alpha, 2),
        }
    }
    meta_path = output_dir / "metadata.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    size_mb = faiss_path.stat().st_size / 1024 / 1024
    print(f"\n[OK] Index sauvegardé dans {output_dir}/")
    print(f"     ├── articles.index  ({size_mb:.1f} MB)")
    print(f"     └── metadata.json   ({len(articles)} articles, alpha={alpha})")


# ──────────────────────────────────────────────
# 7. Main
# ──────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Indexation hybride Image+Texte — Sage X3")
    parser.add_argument("--images_dir",    default=DEFAULT_IMAGES_DIR)
    parser.add_argument("--output_dir",    default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--alpha",         type=float, default=ALPHA_IMAGE,
                        help="Poids image dans l'index [0.0-1.0] (défaut 0.30 = 30%% image, 70%% texte)")
    parser.add_argument("--no_sql",        action="store_true",
                        help="Désactiver l'enrichissement SQL (images seules)")
    parser.add_argument("--no_remove_bg",  action="store_true",
                        help="Désactiver la suppression du fond (plus rapide, moins précis)")
    parser.add_argument("--gpu",           action="store_true",
                        help="Utiliser le GPU si disponible")
    args = parser.parse_args()

    images_dir = Path(args.images_dir)
    output_dir = Path(args.output_dir)
    use_sql    = not args.no_sql
    remove_bg  = not args.no_remove_bg

    print(f"[INFO] Dossier images   : {images_dir}")
    print(f"[INFO] Dossier index    : {output_dir}")
    print(f"[INFO] Alpha image      : {args.alpha} ({round(args.alpha*100)}% image / {round((1-args.alpha)*100)}% texte)")
    print(f"[INFO] Mode SQL         : {'activé' if use_sql else 'désactivé'}")
    print(f"[INFO] Suppression fond : {'activée' if remove_bg else 'désactivée'}")

    if not images_dir.exists():
        print(f"[ERREUR] Dossier introuvable : {images_dir}")
        return

    device   = "cuda" if (args.gpu and torch.cuda.is_available()) else "cpu"
    articles = discover_articles(images_dir)

    if not articles:
        print("[ERREUR] Aucun article trouvé. Vérifiez la structure des dossiers.")
        return

    metadata = {}
    if use_sql:
        codes = [a["code"] for a in articles]
        try:
            metadata = fetch_article_metadata(codes)
        except Exception as e:
            print(f"[WARN] Erreur SQL ({e}). Continuer sans métadonnées texte.")
            use_sql = False

    model, preprocess = load_clip_model(device)
    embeddings        = generate_hybrid_embeddings(
        articles, metadata, model, preprocess,
        device, args.alpha, use_sql, remove_bg
    )
    index             = build_faiss_index(embeddings, use_gpu=args.gpu)
    save_index(index, articles, output_dir, args.alpha)

    print("\n✅ Indexation terminée avec succès !")
    print(f"   → {len(articles)} articles indexés")
    print(f"   → Alpha image={args.alpha} | Texte={round(1-args.alpha,2)}")
    print(f"   → Suppression fond : {'oui' if remove_bg else 'non'}\n")


if __name__ == "__main__":
    main()