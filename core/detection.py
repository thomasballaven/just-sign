"""
core/detection.py — Détection ASL via MediaPipe + modèles ML

Supporte plusieurs modèles en parallèle (un par chanson).
Expose :
    load_models()              — charge les modèles depuis base_dir
    detect_letter()            — prédit une lettre (lissage temporel)
    extract_holistic_feats()   — vecteur features holistic
    extract_seq_feats()        — agrège une séquence en vecteur fixe
    predict_word(seq, model_id) — prédit un mot avec le modèle voulu
    get_word_model_labels(id)  — mots connus par un modèle
"""

import pickle
import numpy as np
from collections import Counter, deque
from pathlib import Path

# ── Registre des modèles ────────────────────────────────────────────────────
# Chaque entrée : { "model", "scaler", "label_encoder", "words", "seq_len" }
_models: dict[str, dict] = {}

# Modèle de lettres (unique)
_letter_model = None

# Buffer lissage temporel lettres
_letter_smooth_buf: deque = deque(maxlen=8)


def load_models(base_dir: Path = Path(".")):
    """
    Charge le modèle de lettres + tous les modèles de mots déclarés
    dans le catalogue de chansons.
    """
    global _letter_model
    _load_letter_model(base_dir)
    _load_word_model("default", base_dir / "models" / "asl_words_model.pkl")
    _load_word_model("happybirthday", base_dir / "models" / "asl_happy_birthday_model.pkl")
    _load_word_model("oldmacdonald",  base_dir / "models" / "oldmacdonald_model.pkl")


def _load_letter_model(base_dir: Path):
    global _letter_model
    for p in [base_dir / "models" / "asl_model.pkl", Path("asl_model.pkl")]:
        if Path(p).exists():
            try:
                with open(p, "rb") as f:
                    _letter_model = pickle.load(f)
                print(f"✓ Letter model loaded ({p})")
            except Exception as e:
                print(f"⚠ Letter model error: {e}")
            break


def _load_word_model(model_id: str, path: Path):
    """Charge un modèle de mots et l'enregistre sous model_id."""
    if not Path(path).exists():
        print(f"⚠ Word model not found: {path}")
        return
    try:
        with open(path, "rb") as f:
            raw = pickle.load(f)
        _models[model_id] = {
            "model":         raw["model"],
            "scaler":        raw["scaler"],
            "label_encoder": raw["label_encoder"],
            "words":         raw.get("words", []),
            "seq_len":       raw.get("sequence_length", 30),
        }
        print(f"✓ Word model [{model_id}] loaded — {len(_models[model_id]['words'])} words, seq={_models[model_id]['seq_len']}")
    except Exception as e:
        print(f"⚠ Word model [{model_id}] error: {e}")


# ── Features ────────────────────────────────────────────────────────────────

def _feats(lm) -> list:
    pts = np.array([[l.x, l.y, l.z] for l in lm.landmark])
    pts -= pts[0]
    pts /= (np.max(np.abs(pts)) + 1e-7)
    return pts.flatten().tolist()


def extract_holistic_feats(result, n_pose: int = 28) -> list:
    """
    Extrait les features holistic.
    n_pose : nombre de landmarks de pose a inclure
      - 28 pour asl_words_model (default)
      - 16 pour asl_happy_birthday_model
      - 28 pour asl_oldmacdonald_model
    """
    feats = []
    for hand in [result.right_hand_landmarks, result.left_hand_landmarks]:
        if hand:
            pts = np.array([[l.x, l.y, l.z] for l in hand.landmark])
            pts -= pts[0]
            pts /= (np.max(np.abs(pts)) + 1e-7)
            feats.extend(pts.flatten())
        else:
            feats.extend([0.0] * 63)
    if result.pose_landmarks:
        pose = np.array([[l.x, l.y, l.z] for l in result.pose_landmarks.landmark[:n_pose]])
        feats.extend(pose.flatten())
    else:
        feats.extend([0.0] * (n_pose * 3))
    return feats


def extract_seq_feats(seq: list) -> list:
    s = np.array(seq, dtype=np.float32)
    return [
        *np.mean(s, axis=0),
        *np.std(s, axis=0),
        *(s[-1] - s[0]),
        *np.mean(np.abs(np.diff(s, axis=0)), axis=0),
    ]


# ── Détection lettre ─────────────────────────────────────────────────────────

def detect_letter(lm, hand_label: str = "Right", target: str = None) -> tuple:
    """
    Prédit la lettre ASL.
    Si target est fourni, booste la probabilité de cette lettre
    pour compenser les imprécisions du modèle KNN.
    """
    raw_label, conf, proba = _predict_letter_raw_full(lm, hand_label, target)
    if raw_label:
        _letter_smooth_buf.append(raw_label)
    buf = list(_letter_smooth_buf)
    if not buf:
        return None, 0.0, None
    most_common, count = Counter(buf).most_common(1)[0]
    return (most_common if count >= 5 else None), conf, None


def _predict_letter_raw_full(lm, hand_label: str, target: str = None) -> tuple:
    """Retourne (label, conf, proba_array)."""
    if _letter_model:
        try:
            feats = []
            for lmk in lm.landmark:
                feats.extend([lmk.x, lmk.y, lmk.z])

            import pandas as pd
            cols = list(_letter_model.feature_names_in_) if hasattr(_letter_model, 'feature_names_in_') else None
            X = pd.DataFrame([feats], columns=cols) if cols else [feats]
            proba = _letter_model.predict_proba(X)[0].copy()

            # Booster la lettre cible si fournie
            if target is not None:
                target_lower = target.lower()
                classes = list(_letter_model.classes_)
                if target_lower in classes:
                    t_idx = classes.index(target_lower)
                    # Boost de 25% sur la probabilité de la lettre cible
                    boost = 0.40
                    proba[t_idx] = min(1.0, proba[t_idx] + boost)
                    # Renormaliser
                    total = proba.sum()
                    if total > 0:
                        proba = proba / total

            idx  = int(np.argmax(proba))
            conf = float(proba[idx])
            if conf < 0.35:
                return None, conf, proba
            return _letter_model.classes_[idx], conf, proba
        except Exception as e:
            pass
    return None, 0.0, None


def _predict_letter_raw(lm, hand_label: str) -> tuple:
    label, conf, _ = _predict_letter_raw_full(lm, hand_label, None)
    return label, conf
    # Fallback géométrique
    pts      = np.array([[l.x, l.y] for l in lm.landmark])
    tip      = [pts[8], pts[12], pts[16], pts[20]]
    mcp      = [pts[5], pts[9],  pts[13], pts[17]]
    ext      = [t[1] < m[1] for t, m in zip(tip, mcp)]
    thumb_ext = pts[4][0] < pts[3][0] if hand_label == "Right" else pts[4][0] > pts[3][0]
    n_ext    = sum(ext)
    if n_ext == 0 and not thumb_ext: return "A", 0.60
    if n_ext == 4 and not thumb_ext: return "B", 0.60
    if n_ext == 1 and ext[0]:        return "D", 0.55
    if n_ext == 0 and thumb_ext:     return "S", 0.55
    return None, 0.0


# ── Détection mot ─────────────────────────────────────────────────────────────

def predict_word(seq_feats: list | None, model_id: str = "default", target: str = None, boost: float = 0.20) -> tuple:
    """
    Prédit un mot avec le modèle identifié par model_id.
    Si target est fourni, booste la probabilité de ce mot (+0.40).
    """
    m = _models.get(model_id)
    if not m or seq_feats is None:
        return None, 0.0
    try:
        X  = m["scaler"].transform([seq_feats])
        pr = m["model"].predict_proba(X)[0].copy()

        # Temperature scaling T=3 pour aplatir la distribution
        # evite que certains mots dominent systematiquement
        T = 3.0
        logits = np.log(pr + 1e-10) / T
        pr = np.exp(logits) / np.exp(logits).sum()

        # Booster le mot cible si fourni
        if target is not None:
            classes = list(m["label_encoder"].classes_)
            target_str = str(target)
            if target_str in classes:
                t_idx = classes.index(target_str)
                pr[t_idx] = min(1.0, pr[t_idx] + boost)
                total = pr.sum()
                if total > 0:
                    pr = pr / total

        idx, conf = int(np.argmax(pr)), float(np.max(pr))
        if conf < 0.35:
            return None, conf
        label = m["label_encoder"].inverse_transform([idx])[0]
        return label, conf
    except Exception:
        return None, 0.0


def get_word_model_labels(model_id: str = "default") -> list:
    """Retourne les mots connus par un modèle."""
    m = _models.get(model_id)
    if not m:
        return []
    try:
        return list(m["label_encoder"].classes_)
    except Exception:
        return []


def get_seq_len(model_id: str = "default") -> int:
    """Retourne la longueur de séquence requise par un modèle."""
    m = _models.get(model_id)
    return m["seq_len"] if m else 30
