"""
==============================================================
  PHASE 2 — SEARCH : Matching trimodal Image + Désignation + Marque
  Sage X3 — Article Image Matcher v3 (rembg)
==============================================================

Modification v3 :
  - Suppression du fond via rembg (modèle u2net, ML-based)
    au lieu de l'approche PIL heuristique précédente
  - Même pipeline que build_index.py :
      image → rembg → fond blanc → autocrop → letterbox 512 → CLIP

Trois modes de recherche disponibles :
  1. Image seule       → search(image_path="photo.jpg")
  2. Trimodal complet  → search(image_path="photo.jpg", designation="NVR 16 PORTS POE", marque="HIKVISION")
  3. Texte seul        → search(designation="NVR 16 PORTS POE", marque="HIKVISION")
  4. Toute combinaison → les poids s'adaptent automatiquement

Usage CLI :
    python search.py --image ./photo.jpg
    python search.py --image ./photo.jpg --designation "NVR 16 PORTS POE" --marque "HIKVISION"
    python search.py --designation "PC PORTABLE CORE I5" --marque "DELL" --top_k 5
    python search.py --image ./photo.jpg --no_remove_bg
"""

import io
import json
import argparse
import numpy as np
from pathlib import Path
from typing import List, Dict, Optional

import torch
import clip
import faiss
from PIL import Image


CLIP_MODEL = "ViT-B/32"

# ──────────────────────────────────────────────
# Poids nominaux pour la fusion trimodale côté REQUÊTE
# ──────────────────────────────────────────────
W_IMAGE       = 0.30
W_DESIGNATION = 0.55
W_MARQUE      = 0.15

CONFIDENCE_LEVELS = [
    (0.92, "Très élevée ✅"),
    (0.82, "Élevée ✅"),
    (0.68, "Moyenne ⚠️"),
    (0.0,  "Faible ❌"),
]


# ══════════════════════════════════════════════
# SUPPRESSION DE FOND — rembg (identique à build_index.py)
# ══════════════════════════════════════════════
_rembg_session = None


def get_rembg_session():
    """Charge la session rembg une seule fois (modèle u2net ~175 MB)."""
    global _rembg_session
    if _rembg_session is None:
        try:
            from rembg import new_session
            print("[INFO] Chargement rembg (u2net)...")
            _rembg_session = new_session("u2net")
            print("[OK] rembg prêt.")
        except ImportError:
            raise ImportError(
                "rembg non installé.\n"
                "Installez avec : pip install rembg onnxruntime\n"
                "Ou désactivez avec --no_remove_bg"
            )
    return _rembg_session


def remove_background_white(img: Image.Image) -> Image.Image:
    """
    Supprime le fond avec rembg et remplace par blanc pur.
    Même fonction que build_index.py → résultats cohérents.

    Pipeline :
        1. rembg u2net → RGBA (canal alpha = masque objet ML)
        2. Composition sur fond blanc RGB
        3. Autocrop (enlève les marges blanches)
        4. Letterbox carré 512×512 sur fond blanc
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
    white_bg.paste(rgba, mask=rgba.split()[3])
    rgb = white_bg.convert("RGB")

    # Crop autour de l'objet + letterbox
    rgb = _autocrop_white(rgb)
    rgb = _letterbox(rgb, size=512)
    return rgb


def _autocrop_white(img: Image.Image, threshold: int = 240) -> Image.Image:
    """Coupe les marges blanches autour de l'objet (marge 5%)."""
    arr = np.array(img)
    non_white = np.any(arr < threshold, axis=2)
    rows = np.any(non_white, axis=1)
    cols = np.any(non_white, axis=0)
    if not rows.any():
        return img
    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]
    h, w = arr.shape[:2]
    mr = max(int((rmax - rmin) * 0.05), 4)
    mc = max(int((cmax - cmin) * 0.05), 4)
    return img.crop((
        max(0, cmin - mc), max(0, rmin - mr),
        min(w, cmax + mc + 1), min(h, rmax + mr + 1)
    ))


def _letterbox(img: Image.Image, size: int = 512) -> Image.Image:
    """Redimensionne en carré avec fond blanc (letterbox)."""
    img.thumbnail((size, size), Image.LANCZOS)
    canvas = Image.new("RGB", (size, size), (255, 255, 255))
    canvas.paste(img, ((size - img.width) // 2, (size - img.height) // 2))
    return canvas


# ══════════════════════════════════════════════
# MATCHER
# ══════════════════════════════════════════════
class ArticleMatcher:
    """
    Moteur de matching trimodal Image + Désignation + Marque pour Sage X3.

    Architecture :
    ┌─────────────────────────────────────────────────────────┐
    │  INDEX  (construit par build_index.py)                  │
    │  Vecteurs hybrides : α·img_article + (1-α)·txt_article  │
    │  Images indexées avec rembg → fond blanc                │
    └─────────────────────────────────────────────────────────┘
                  ↕  similarité cosinus (FAISS IndexFlatIP)
    ┌─────────────────────────────────────────────────────────┐
    │  VECTEUR REQUÊTE  (construit ici à la volée)            │
    │  q = normalize(                                         │
    │        w_img · encode_image(rembg(photo_fournisseur))   │
    │      + w_des · encode_text("désignation: " + texte)     │
    │      + w_mar · encode_text("marque " + texte)           │
    │      )                                                  │
    └─────────────────────────────────────────────────────────┘
    """

    def __init__(self, index_dir: str = "./index", device: Optional[str] = None):
        self.index_dir    = Path(index_dir)
        self.device       = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.use_rembg    = True   # peut être surchargé : matcher.use_rembg = False
        self._load()

    # ──────────────────────────────────────────────
    # Chargement index + modèle CLIP
    # ──────────────────────────────────────────────
    def _load(self):
        meta_path = self.index_dir / "metadata.json"
        if not meta_path.exists():
            raise FileNotFoundError(
                f"metadata.json introuvable dans {self.index_dir}. "
                "Lancez d'abord build_index.py"
            )
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)

        self.articles:         List[Dict] = meta["articles"]
        self.alpha:            float      = meta.get("alpha", 0.5)
        self.hybrid:           bool       = meta.get("hybrid", False)
        self.index_remove_bg:  bool       = meta.get("remove_bg", True)

        print(f"[OK] {len(self.articles)} articles chargés.")
        print(f"[INFO] Index hybride={self.hybrid} | alpha={self.alpha} | "
              f"index_bg_supprimé={self.index_remove_bg}")

        index_path = self.index_dir / "articles.index"
        if not index_path.exists():
            raise FileNotFoundError(f"articles.index introuvable dans {self.index_dir}")
        self.index = faiss.read_index(str(index_path))
        if hasattr(self.index, "nprobe"):
            self.index.nprobe = 10

        print(f"[INFO] Chargement CLIP ({CLIP_MODEL}) sur {self.device}...")
        self.model, self.preprocess = clip.load(CLIP_MODEL, device=self.device)
        self.model.eval()
        print("[OK] Prêt — modes : image / texte / bimodal / trimodal.")

    # ──────────────────────────────────────────────
    # Encodeurs élémentaires
    # ──────────────────────────────────────────────
    def _encode_image(self, image_path: str) -> np.ndarray:
        """
        Charge, prépare et encode une image fournisseur.

        Si use_rembg=True ET l'index a été construit avec rembg :
            → applique remove_background_white() (rembg u2net)
        Sinon :
            → simple letterbox 512×512 fond blanc

        Le traitement doit être identique à celui appliqué lors
        de l'indexation pour que les vecteurs soient comparables.
        """
        img = Image.open(image_path).convert("RGB")

        if self.use_rembg and self.index_remove_bg:
            try:
                img = remove_background_white(img)
            except Exception as e:
                print(f"[WARN] rembg échoué ({e}) → letterbox simple")
                img = _letterbox(img, size=512)
        else:
            # Pas de rembg → au moins normaliser la taille et le fond
            img = _letterbox(img, size=512)

        tensor = self.preprocess(img).unsqueeze(0).to(self.device)
        with torch.no_grad():
            emb = self.model.encode_image(tensor).float()
            emb = emb / emb.norm(dim=-1, keepdim=True)
        return emb.cpu().numpy().astype("float32")

    def _encode_text(self, text: str) -> np.ndarray:
        """Encode un texte → vecteur L2-normalisé (1, 512) float32."""
        tokens = clip.tokenize([text], truncate=True).to(self.device)
        with torch.no_grad():
            emb = self.model.encode_text(tokens).float()
            emb = emb / emb.norm(dim=-1, keepdim=True)
        return emb.cpu().numpy().astype("float32")

    # ──────────────────────────────────────────────
    # Construction du vecteur requête fusionné
    # ──────────────────────────────────────────────
    def _build_query_vector(
        self,
        image_path:  Optional[str],
        designation: Optional[str],
        marque:      Optional[str],
    ) -> tuple:
        """
        Construit le vecteur requête trimodal.

        Redistribution automatique des poids si une entrée est absente :
          image seule            → img=1.00
          image + désignation    → img=0.35, des=0.65
          image + marque         → img=0.67, mar=0.33
          image + désig + marque → img=0.30, des=0.55, mar=0.15
          désignation + marque   → des=0.79, mar=0.21
          désignation seule      → des=1.00
        """
        has_image = bool(image_path and Path(str(image_path)).exists())
        has_desig = bool(designation and str(designation).strip())
        has_marq  = bool(marque and str(marque).strip())

        if not has_image and not has_desig and not has_marq:
            raise ValueError("Au moins une entrée requise : image, désignation ou marque.")

        # Poids nominaux → 0 si entrée absente
        w_img = W_IMAGE       if has_image else 0.0
        w_des = W_DESIGNATION if has_desig else 0.0
        w_mar = W_MARQUE      if has_marq  else 0.0

        # Re-normalisation pour que la somme = 1.0
        total = w_img + w_des + w_mar
        w_img /= total
        w_des /= total
        w_mar /= total

        # Mode label
        n_active = sum([has_image, has_desig, has_marq])
        if n_active == 1:
            mode = "image" if has_image else ("designation" if has_desig else "marque")
        elif n_active == 2:
            mode = "bimodal"
        else:
            mode = "trimodal"

        # Log des contributions
        log_parts = []
        if has_image: log_parts.append(f"image({w_img:.2f})")
        if has_desig: log_parts.append(f"désig({w_des:.2f})")
        if has_marq:  log_parts.append(f"marque({w_mar:.2f})")
        print(f"[INFO] Requête {mode} : {' + '.join(log_parts)}")

        v_img, v_des, v_mar = None, None, None
        q_vec = np.zeros((1, 512), dtype="float32")

        if has_image:
            v_img  = self._encode_image(image_path)
            q_vec += w_img * v_img

        if has_desig:
            v_des  = self._encode_text(f"désignation article : {designation.strip()}")
            q_vec += w_des * v_des

        if has_marq:
            v_mar  = self._encode_text(f"marque {marque.strip()}")
            q_vec += w_mar * v_mar

        # Re-normalisation L2
        norm = float(np.linalg.norm(q_vec))
        if norm > 1e-8:
            q_vec /= norm

        return q_vec.astype("float32"), v_img, v_des, v_mar, mode

    # ──────────────────────────────────────────────
    # Reconstruction vecteur article depuis FAISS
    # ──────────────────────────────────────────────
    def _reconstruct_article_vec(self, idx: int) -> Optional[np.ndarray]:
        """Récupère le vecteur stocké dans l'index (IndexFlatIP uniquement)."""
        try:
            if hasattr(self.index, "reconstruct"):
                v = np.zeros(512, dtype="float32")
                self.index.reconstruct(int(idx), v)
                return v.reshape(1, -1)
        except Exception:
            pass
        return None

    # ──────────────────────────────────────────────
    # Recherche principale
    # ──────────────────────────────────────────────
    def search(
        self,
        image_path:  Optional[str] = None,
        designation: Optional[str] = None,
        marque:      Optional[str] = None,
        top_k:       int           = 5,
        search_mult: int           = 4,
    ) -> List[Dict]:
        """
        Recherche les articles les plus similaires.

        Args:
            image_path  : Photo fournisseur (rembg appliqué automatiquement)
            designation : Désignation saisie par l'utilisateur (partielle OK)
            marque      : Marque saisie (partielle OK)
            top_k       : Nombre de résultats
            search_mult : Facteur FAISS avant re-tri (défaut 4)

        Returns:
            Liste de dicts avec rank, code, score, score_breakdown,
            confidence, designation, marque, famille, categorie,
            image_path, query_mode
        """
        q_vec, v_img, v_des, v_mar, mode = self._build_query_vector(
            image_path, designation, marque
        )

        n_candidates = min(top_k * search_mult, len(self.articles))
        scores, indices = self.index.search(q_vec, n_candidates)

        candidates = []
        for idx, score in zip(indices[0], scores[0]):
            if idx < 0 or idx >= len(self.articles):
                continue
            art = self.articles[idx]

            # ── Score breakdown par modalité ──
            breakdown = {}

            if v_img is not None:
                v_art = self._reconstruct_article_vec(idx)
                if v_art is not None:
                    breakdown["image"] = round(float(np.dot(v_img, v_art.T)[0][0]), 4)

            if v_des is not None:
                art_desig = art.get("designation", "") or ""
                if art_desig.strip():
                    v_art_des = self._encode_text(f"désignation article : {art_desig}")
                    breakdown["designation"] = round(
                        float(np.dot(v_des, v_art_des.T)[0][0]), 4
                    )

            if v_mar is not None:
                art_marque = art.get("marque", "") or ""
                if art_marque.strip():
                    v_art_mar = self._encode_text(f"marque {art_marque}")
                    breakdown["marque"] = round(
                        float(np.dot(v_mar, v_art_mar.T)[0][0]), 4
                    )

            candidates.append({
                "code":            art["code"],
                "score":           round(float(score), 4),
                "score_breakdown": breakdown,
                "designation":     art.get("designation", ""),
                "marque":          art.get("marque", ""),
                "famille":         art.get("famille", ""),
                "categorie":       art.get("categorie", ""),
                "image_path":      art.get("image_path", ""),
                "query_mode":      mode,
            })

        candidates.sort(key=lambda x: x["score"], reverse=True)

        return [
            {
                "rank":            rank,
                "code":            c["code"],
                "score":           c["score"],
                "score_breakdown": c["score_breakdown"],
                "confidence":      self._score_to_confidence(c["score"]),
                "designation":     c["designation"],
                "marque":          c["marque"],
                "famille":         c["famille"],
                "categorie":       c["categorie"],
                "image_path":      c["image_path"],
                "query_mode":      c["query_mode"],
            }
            for rank, c in enumerate(candidates[:top_k], start=1)
        ]

    # ──────────────────────────────────────────────
    # Batch search
    # ──────────────────────────────────────────────
    def search_batch(self, items: List[Dict], top_k: int = 1) -> List[Dict]:
        """
        Batch : chaque item peut avoir image_path + designation + marque.

        Args:
            items : [{"image_path": "...", "designation": "...", "marque": "..."}, ...]
        """
        results = []
        for item in items:
            try:
                matches = self.search(
                    image_path  = item.get("image_path"),
                    designation = item.get("designation"),
                    marque      = item.get("marque"),
                    top_k       = top_k,
                )
                results.append({"query": item, "status": "ok", "matches": matches})
            except Exception as e:
                results.append({"query": item, "status": f"erreur: {e}", "matches": []})
        return results

    @staticmethod
    def _score_to_confidence(score: float) -> str:
        for threshold, label in CONFIDENCE_LEVELS:
            if score >= threshold:
                return label
        return "Faible ❌"


# ──────────────────────────────────────────────
# Affichage CLI
# ──────────────────────────────────────────────
def print_results(results: List[Dict], query_info: str = ""):
    print(f"\n{'='*76}")
    if query_info:
        print(f"  Requête : {query_info}")
    print(f"{'='*76}")
    if not results:
        print("  Aucun résultat.")
        return
    print(f"  {'#':<4} {'Code':<14} {'Score':<8} {'Marque':<14} "
          f"{'Désignation':<26} {'Mode':<10} Confiance")
    print(f"  {'-'*74}")
    for r in results:
        desig = (r["designation"] or "")[:25]
        marq  = (r["marque"] or "")[:13]
        print(
            f"  #{r['rank']:<3} {r['code']:<14} {r['score']:<8.4f} "
            f"{marq:<14} {desig:<26} {r['query_mode']:<10} {r['confidence']}"
        )
        if r.get("score_breakdown"):
            bd    = r["score_breakdown"]
            parts = [f"{k}={v:.3f}" for k, v in bd.items() if v is not None]
            if parts:
                print(f"       └ breakdown : {' | '.join(parts)}")
    print(f"{'='*76}\n")


# ──────────────────────────────────────────────
# Main CLI
# ──────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Matching trimodal Image + Désignation + Marque → Sage X3"
    )
    parser.add_argument("--image",        default=None, help="Photo fournisseur")
    parser.add_argument("--designation",  default=None, help="Ex: 'NVR 16 PORTS POE 4K'")
    parser.add_argument("--marque",       default=None, help="Ex: 'HIKVISION'")
    parser.add_argument("--index_dir",    default="./index2")
    parser.add_argument("--top_k",        type=int, default=5)
    parser.add_argument("--no_remove_bg", action="store_true",
                        help="Désactiver rembg pour cette image fournisseur")
    args = parser.parse_args()

    if not args.image and not args.designation and not args.marque:
        parser.error("Au moins un parmi --image / --designation / --marque requis.")

    matcher = ArticleMatcher(index_dir=args.index_dir)
    matcher.use_rembg = not args.no_remove_bg

    # Charger rembg en avance si nécessaire (évite le délai au premier appel)
    if matcher.use_rembg and matcher.index_remove_bg and args.image:
        get_rembg_session()

    results = matcher.search(
        image_path  = args.image,
        designation = args.designation,
        marque      = args.marque,
        top_k       = args.top_k,
    )

    parts = []
    if args.image:       parts.append(f"image={Path(args.image).name}")
    if args.designation: parts.append(f"désig='{args.designation}'")
    if args.marque:      parts.append(f"marque='{args.marque}'")
    print_results(results, " | ".join(parts))


if __name__ == "__main__":
    main()