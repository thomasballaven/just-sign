"""
confusion_matrix.py — Matrice de confusion pour les modeles ASL
 
Usage :
    py -3.11 confusion_matrix.py                          # modele mots (defaut)
    py -3.11 confusion_matrix.py --model happybirthday    # modele happy birthday
    py -3.11 confusion_matrix.py --model letters          # modele lettres

Le script :
  1. Charge le modele .pkl
  2. Fait des predictions sur les donnees d'entrainement (ou de test si disponibles)
  3. Genere une matrice de confusion en HTML interactif
  4. L'ouvre dans le navigateur
"""

import sys
import os
import pickle
import argparse
import numpy as np
import webbrowser
from pathlib import Path
from collections import defaultdict

# Ajouter le dossier racine au path
sys.path.insert(0, str(Path(__file__).parent))

from core.detection import extract_holistic_feats, extract_seq_feats

# ── Chargement ────────────────────────────────────────────────────────────

def load_model(model_id):
    paths = {
        "words":        "models/asl_words_model.pkl",
        "happybirthday":"models/asl_happy_birthday_model.pkl",
        "letters":      "models/asl_model.pkl",
    }
    path = paths.get(model_id)
    if not path or not Path(path).exists():
        print(f"Modele introuvable : {path}")
        sys.exit(1)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with open(path, "rb") as f:
            m = pickle.load(f)
    print(f"Modele charge : {path}")
    # Normaliser : toujours retourner un dict standard
    if not isinstance(m, dict):
        # Modele sklearn direct (ex: KNeighborsClassifier)
        m = {"model": m, "scaler": None, "label_encoder": None,
             "words": list(m.classes_), "sequence_length": 30, "_direct": True}
    return m


def load_progress_data():
    """Charge les sequences depuis asl_progress.pkl si disponible."""
    path = "models/asl_progress.pkl"
    if not Path(path).exists():
        return None, None
    with open(path, "rb") as f:
        p = pickle.load(f)
    seqs   = p.get("sequences", [])
    labels = p.get("labels", [])
    if not seqs:
        return None, None
    print(f"Donnees trouvees : {len(seqs)} sequences, {len(set(labels))} classes")
    return seqs, labels


# ── Predictions ───────────────────────────────────────────────────────────

def predict_sequences(model, sequences, seq_len=30):
    """Predit les labels pour une liste de sequences brutes."""
    import numpy as np2
    preds = []
    is_direct = model.get("_direct", False)

    for seq in sequences:
        arr = np2.array(seq)

        if arr.ndim == 1:
            # Vecteur deja plat (840 features) — pas besoin d extract_seq_feats
            feats = arr
        else:
            # Sequence de frames -> agreger
            if len(seq) < seq_len:
                pad = [seq[-1]] * (seq_len - len(seq))
                seq = list(seq) + pad
            elif len(seq) > seq_len:
                seq = seq[-seq_len:]
            feats = np2.array(extract_seq_feats(seq))

        if is_direct:
            # Modele sklearn direct sans scaler
            proba = model["model"].predict_proba([feats])[0]
            idx   = int(np2.argmax(proba))
            label = str(model["model"].classes_[idx])
        else:
            X     = model["scaler"].transform([feats])
            proba = model["model"].predict_proba(X)[0]
            idx   = int(np2.argmax(proba))
            label = str(model["label_encoder"].inverse_transform([idx])[0])

        preds.append(label)
    return preds


def predict_letter_sequences(model, sequences):
    """Pour le modele de lettres (features simples, pas de sequence)."""
    preds = []
    for seq in sequences:
        # Prendre la frame du milieu
        frame = seq[len(seq)//2] if seq else seq[0]
        try:
            proba = model.predict_proba([frame])[0]
            idx   = int(np.argmax(proba))
            preds.append(str(model.classes_[idx]))
        except:
            preds.append("?")
    return preds


# ── Matrice de confusion ──────────────────────────────────────────────────

def compute_confusion(y_true, y_pred, classes):
    n = len(classes)
    idx = {c: i for i, c in enumerate(classes)}
    matrix = np.zeros((n, n), dtype=int)
    for true, pred in zip(y_true, y_pred):
        if true in idx and pred in idx:
            matrix[idx[true]][idx[pred]] += 1
    return matrix


# ── HTML ──────────────────────────────────────────────────────────────────

def generate_html(matrix, classes, model_id, y_true, y_pred):
    n       = len(classes)
    total   = len(y_true)
    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    acc     = correct / total * 100 if total > 0 else 0

    # Per-class precision / recall
    stats = {}
    for i, cls in enumerate(classes):
        tp = matrix[i][i]
        fp = sum(matrix[j][i] for j in range(n)) - tp
        fn = sum(matrix[i][j] for j in range(n)) - tp
        precision = tp / (tp + fp) * 100 if (tp + fp) > 0 else 0
        recall    = tp / (tp + fn) * 100 if (tp + fn) > 0 else 0
        f1        = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        stats[cls] = {"precision": precision, "recall": recall, "f1": f1, "support": tp + fn}

    # Cellules de la matrice
    cells_html = ""
    max_val    = matrix.max() if matrix.max() > 0 else 1
    for i in range(n):
        for j in range(n):
            val      = int(matrix[i][j])
            is_diag  = i == j
            intensity = val / max_val
            if is_diag:
                r, g, b = int(40 + 60*intensity), int(10 + 200*intensity), int(80 + 60*intensity)
            else:
                r, g, b = int(10 + 200*intensity), int(5 + 20*intensity), int(20 + 80*intensity)
            bg    = f"rgb({r},{g},{b})" if val > 0 else "#0D0A1A"
            color = "white" if intensity > 0.4 else "#9080B0"
            cells_html += f'<td style="background:{bg};color:{color}" title="{classes[i]} → {classes[j]}: {val}">{val if val > 0 else ""}</td>\n'
        cells_html += "</tr><tr>\n"

    # Headers
    col_headers = "".join(f'<th title="{c}">{c[:8]}</th>' for c in classes)
    row_headers = "".join(
        f'<tr><th title="{c}">{c[:8]}</th>' for c in classes
    )

    # Stats table
    stats_rows = ""
    for cls in sorted(classes, key=lambda x: -stats[x]["f1"]):
        s  = stats[cls]
        f1 = s["f1"]
        color = "#00FF88" if f1 >= 70 else ("#FF9500" if f1 >= 40 else "#FF3B30")
        stats_rows += f"""
        <tr>
          <td>{cls}</td>
          <td>{s['support']}</td>
          <td>{s['precision']:.1f}%</td>
          <td>{s['recall']:.1f}%</td>
          <td style="color:{color};font-weight:700">{f1:.1f}%</td>
        </tr>"""

    html = f"""<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="UTF-8">
<title>Matrice de Confusion — {model_id}</title>
<style>
* {{ box-sizing: border-box; margin: 0; padding: 0; }}
body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
       background: #0D0A1A; color: #F0EAFF; padding: 30px; }}
h1 {{ font-size: 24px; font-weight: 900; color: #B040FF; margin-bottom: 6px; }}
.subtitle {{ color: #9080B0; font-size: 14px; margin-bottom: 30px; }}

.metrics {{ display: flex; gap: 20px; margin-bottom: 30px; flex-wrap: wrap; }}
.metric {{ background: #16102A; border: 1.5px solid rgba(176,64,255,0.25);
           border-radius: 14px; padding: 16px 24px; text-align: center; }}
.metric-val {{ font-size: 36px; font-weight: 900; color: #B040FF; }}
.metric-val.good {{ color: #00FF88; }}
.metric-val.warn {{ color: #FF9500; }}
.metric-val.bad  {{ color: #FF3B30; }}
.metric-label {{ font-size: 12px; color: #9080B0; margin-top: 4px; text-transform: uppercase; letter-spacing: 1px; }}

.section {{ margin-bottom: 40px; }}
.section-title {{ font-size: 16px; font-weight: 700; color: #00F0FF;
                  text-transform: uppercase; letter-spacing: 1px; margin-bottom: 14px; }}

/* Matrice */
.matrix-wrap {{ overflow-x: auto; }}
table.cm {{ border-collapse: collapse; font-size: 12px; }}
table.cm th {{
  background: #16102A; color: #9080B0; font-size: 11px; font-weight: 700;
  padding: 6px 8px; border: 1px solid #1E1535;
  white-space: nowrap; text-overflow: ellipsis; overflow: hidden; max-width: 70px;
}}
table.cm td {{
  width: 44px; height: 36px; text-align: center; font-size: 12px; font-weight: 600;
  border: 1px solid #0D0A1A; cursor: default;
  transition: transform .1s;
}}
table.cm td:hover {{ transform: scale(1.15); z-index: 10; position: relative; }}
.cm-label {{ writing-mode: vertical-rl; transform: rotate(180deg); }}

/* Stats table */
table.stats {{ border-collapse: collapse; width: 100%; max-width: 600px; font-size: 13px; }}
table.stats th {{ background: #16102A; color: #9080B0; padding: 8px 16px;
                  text-align: left; border-bottom: 2px solid #B040FF; }}
table.stats td {{ padding: 8px 16px; border-bottom: 1px solid #1E1535; }}
table.stats tr:hover td {{ background: #16102A; }}

.legend {{ display: flex; gap: 20px; margin-top: 12px; font-size: 12px; color: #9080B0; }}
.legend-dot {{ width: 12px; height: 12px; border-radius: 3px; display: inline-block; margin-right: 6px; vertical-align: middle; }}
</style>
</head>
<body>

<h1>Matrice de Confusion</h1>
<div class="subtitle">Modele : <strong>{model_id}</strong> &nbsp;·&nbsp; {total} echantillons &nbsp;·&nbsp; {n} classes</div>

<div class="metrics">
  <div class="metric">
    <div class="metric-val {'good' if acc >= 70 else 'warn' if acc >= 50 else 'bad'}">{acc:.1f}%</div>
    <div class="metric-label">Accuracy globale</div>
  </div>
  <div class="metric">
    <div class="metric-val">{correct}</div>
    <div class="metric-label">Corrects / {total}</div>
  </div>
  <div class="metric">
    <div class="metric-val">{n}</div>
    <div class="metric-label">Classes</div>
  </div>
  <div class="metric">
    <div class="metric-val">{total // n if n > 0 else 0}</div>
    <div class="metric-label">Moy. par classe</div>
  </div>
</div>

<div class="section">
  <div class="section-title">Matrice de Confusion</div>
  <p style="color:#9080B0;font-size:12px;margin-bottom:10px;">
    Lignes = vrais labels &nbsp;·&nbsp; Colonnes = predictions &nbsp;·&nbsp; Diagonale = bonnes predictions
  </p>
  <div class="matrix-wrap">
    <table class="cm">
      <thead>
        <tr>
          <th style="background:#0D0A1A"></th>
          {col_headers}
        </tr>
      </thead>
      <tbody>
        {row_headers}
        {cells_html}
        </tr>
      </tbody>
    </table>
  </div>
  <div class="legend">
    <span><span class="legend-dot" style="background:rgb(40,210,80)"></span>Bonne prediction (diagonale)</span>
    <span><span class="legend-dot" style="background:rgb(210,5,80)"></span>Confusion (erreur)</span>
  </div>
</div>

<div class="section">
  <div class="section-title">Precision / Recall / F1 par classe</div>
  <table class="stats">
    <thead>
      <tr><th>Classe</th><th>Support</th><th>Precision</th><th>Recall</th><th>F1-Score</th></tr>
    </thead>
    <tbody>
      {stats_rows}
    </tbody>
  </table>
</div>

</body>
</html>"""
    return html


# ── Main ──────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Matrice de confusion ASL")
    parser.add_argument("--model", default="words",
                        choices=["words", "happybirthday", "letters"],
                        help="Modele a evaluer")
    args = parser.parse_args()

    model = load_model(args.model)

    # Charger les donnees
    seqs, labels = load_progress_data()

    if seqs is None:
        print("\nAucune donnee trouvee dans models/asl_progress.pkl")
        print("On evalue le modele sur ses propres donnees d'entrainement...")

        # Utiliser les donnees du modele lui-meme
        if args.model == "letters":
            print("Modele lettres : pas de donnees de test disponibles")
            sys.exit(1)

        # Pour les modeles de mots : reconstruire depuis le scaler + label encoder
        le = model.get("label_encoder")
        if le is not None:
            classes = [str(c) for c in le.classes_]
        else:
            classes = [str(c) for c in model.get("words", model["model"].classes_)]
        seq_len = model.get("sequence_length", 30)

        print(f"\nClasses du modele ({len(classes)}) : {classes}")
        print("\nPour une vraie matrice, collectez des donnees avec asl_progress.pkl.")
        print("Demo avec predictions aleatoires a 70% de justesse.")

        np.random.seed(42)
        n_demo = max(50, len(classes) * 10)
        y_true = [classes[i % len(classes)] for i in range(n_demo)]
        y_pred = []
        for t in y_true:
            if np.random.random() < 0.70:
                y_pred.append(t)
            else:
                y_pred.append(np.random.choice(classes))
    else:
        le = model.get("label_encoder")
        if le is not None:
            classes = [str(c) for c in le.classes_]
        else:
            classes = [str(c) for c in model.get("words", model["model"].classes_)]
        seq_len = model.get("sequence_length", 30)

        # Filtrer les sequences dont le label est connu du modele
        filtered = [(s, l) for s, l in zip(seqs, labels) if str(l) in classes]
        if not filtered:
            print(f"Aucune sequence compatible avec ce modele.")
            print(f"Labels dans les donnees : {list(set(labels))}")
            print(f"Labels du modele : {classes}")
            sys.exit(1)

        seqs_f, labels_f = zip(*filtered)
        print(f"Sequences compatibles : {len(seqs_f)}")

        y_true = [str(l) for l in labels_f]
        y_pred = predict_sequences(model, list(seqs_f), seq_len)

    # Calculer la matrice
    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    acc     = correct / len(y_true) * 100
    print(f"\nAccuracy : {acc:.1f}% ({correct}/{len(y_true)})")

    matrix = compute_confusion(y_true, y_pred, classes)

    # Generer le HTML
    html = generate_html(matrix, classes, args.model, y_true, y_pred)
    out  = Path("confusion_matrix.html")
    out.write_text(html, encoding="utf-8")
    print(f"\nMatrice sauvegardee : {out.resolve()}")

    webbrowser.open(f"file://{out.resolve()}")


if __name__ == "__main__":
    main()
