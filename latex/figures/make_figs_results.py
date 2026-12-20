"""Figuras de resultados del informe (secciones 5 y 6).

    python make_figs_results.py      # desde latex/figures/

fig_fair.png     comparación en el test separando "mismos datos de entrenamiento" del resto
fig_hparams.png  búsqueda de hiperparámetros del LLM v5 (val loss, semilla 2)

Para rellenar los huecos: poner el val loss / test en HPARAMS (None = pendiente) y volver a ejecutar.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COL = {"tr": "#2e8b57", "llm": "#3b6fb6", "chr": "#e07b2a", "ref": "#555555"}
SGP4 = 62.52

# ------------------------------------------------------------------ fig_fair
# (etiqueta, test 3D km, familia, nota de entrenamiento, puntos individuales)
FAIR = [
    ("Transformer n°3", 48.5, "tr", "5 nets, 163 k params", None),
    ("LLM v5 (Qwen + LoRA)", 60.85, "llm", "3 seeds, 8.8 M params", [59.11, 61.81, 61.63]),
    ("Chronos-T5 small", 63.23, "chr", "zero-shot, 0 params", None),
]
OTHER = [
    ("Transformer n°12", 43.9, "tr", "270 obj. + val. weeks, 10 nets", None),
    ("LLM v4 (40 TLEs, m)", 60.31, "llm", "1 run", None),
    ("LLM v1 (5 TLEs)", 62.14, "llm", "1 run", None),
    ("Chronos-T5 base + LoRA", 71.16, "chr", "original pipeline", None),
]

fig, ax = plt.subplots(figsize=(7.2, 3.6))
rows = [("A", r) for r in FAIR] + [("gap", None)] + [("B", r) for r in OTHER]
y = 0
yt, yl = [], []
for kind, r in rows:
    if kind == "gap":
        y += 0.6
        continue
    lab, v, fam, note, pts = r
    alpha = 1.0 if kind == "A" else 0.45
    ax.barh(y, v, color=COL[fam], alpha=alpha, height=0.62, edgecolor="white", linewidth=2)
    txt = f"{v:.2f}" if fam != "tr" else f"{v:.1f}"
    if pts:
        sd = np.std(pts, ddof=1)
        ax.errorbar(v, y, xerr=sd, color="black", capsize=3, lw=1.2)
        ax.scatter(pts, [y] * len(pts), s=14, color="white", edgecolor="black", zorder=3)
        txt = f"{v:.2f} ± {sd:.2f}"
    ax.text(max(v + (2.6 if pts else 0.8), SGP4 + 1.2), y, f"{txt}   ({note})", va="center", fontsize=8.5)
    yt.append(y)
    yl.append(lab)
    y += 1
ax.axvline(SGP4, color=COL["ref"], ls=":", lw=1.5)
ax.text(SGP4, y - 0.15, "SGP4 alone: 62.5", ha="center", va="top", fontsize=8.5, color=COL["ref"], bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
ax.set_yticks(yt)
ax.set_yticklabels(yl, fontsize=9)
ax.tick_params(axis="x", labelsize=9)
ax.set_ylim(y + 0.45, -0.9)
ax.set_xlim(30, 100)
ax.set_xlabel("Test 3D RMSE (km), 20 common objects — lower is better", fontsize=9)
ax.text(30.5, -0.55, "Same training data: 20 objects, training block only",
        fontsize=8.5, weight="bold", va="bottom")
ax.text(30.5, len(FAIR) + 0.05, "Other settings (not like-for-like)",
        fontsize=8.5, weight="bold", color="#666666", va="bottom")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig("fig_fair.png", dpi=300)
fig.savefig("fig_fair.pdf")
plt.close(fig)

# ------------------------------------------------------------------ fig_hparams
# Una variable cada vez sobre v5, semilla 2. None = pendiente (dejar hueco).
HPARAMS = [
    # (etiqueta, val loss, test 3D km)
    ("lr 1e-4", 1.377, 60.90),
    ("lr 2e-4\n(default)", 1.378, 61.81),
    ("lr 5e-4", 1.369, 62.12),
    ("2 epochs", 1.381, 60.64),
    ("rank 64", 1.377, 61.53),
]
SEED_BAND = (1.371, 1.378)  # val loss de las semillas 2 y 3 con la config por defecto

fig, ax = plt.subplots(figsize=(6.0, 2.8))
x = np.arange(len(HPARAMS))
ax.axhspan(*SEED_BAND, color="#cccccc", alpha=0.6, lw=0)
ax.text(len(HPARAMS) - 0.5, SEED_BAND[1] + 0.0008, "seed-to-seed spread", ha="right",
        fontsize=7.5, color="#555555")
for i, (lab, vl, te) in enumerate(HPARAMS):
    if vl is None:
        ax.scatter(i, np.mean(SEED_BAND), marker="o", s=60, facecolor="white",
                   edgecolor="#999999", ls="--")
        ax.text(i, np.mean(SEED_BAND) - 0.004, "pending", ha="center", fontsize=8, color="#999999")
    else:
        ax.scatter(i, vl, s=60, color=COL["llm"], zorder=3)
        ax.text(i, vl + 0.0025, f"{vl:.3f}\ntest {te:.1f}", ha="center", fontsize=7.5)
ax.set_xticks(x)
ax.set_xticklabels([h[0] for h in HPARAMS], fontsize=8.5)
ax.set_ylabel("best validation loss")
ax.set_ylim(1.355, 1.395)
ax.set_title("LLM v5: one hyperparameter at a time (seed 2)", fontsize=9.5)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig("fig_hparams.png", dpi=200)
plt.close(fig)
print("ok")

# ------------------------------------------------------------------ fig_val
# Validación, 20 objetos (mismas parejas). Chronos LoRA: pipeline original. El LLM no tiene RMSE de validación en km.
VAL = [
    ("Transformer (arch. 3, 5 nets)", 30.06, "tr"),
    ("MLP (same inputs)", 34.26, "tr"),
    ("LSTM (same inputs)", 34.28, "tr"),
    ("Chronos small, LoRA r64, 10 % data", 36.99, "chr"),
    ("Chronos small, zero-shot (corrected)", 37.75, "chr"),
]
fig, ax = plt.subplots(figsize=(6.4, 2.4))
for k, (lab, v, fam) in enumerate(VAL):
    ax.barh(k, v, color=COL[fam], alpha=1.0 if "Transformer" in lab or "Chronos" in lab else 0.55,
            height=0.6, edgecolor="white", linewidth=2)
    ax.text(v + 0.3, k, f"{v:.2f}", va="center", fontsize=8)
ax.axvline(36.86, color=COL["ref"], ls=":", lw=1.5)
ax.text(36.86 - 0.2, -0.55, "SGP4 alone 36.86", fontsize=8, color=COL["ref"], ha="right")
ax.set_yticks(range(len(VAL)))
ax.set_yticklabels([v[0] for v in VAL], fontsize=8.5)
ax.invert_yaxis()
ax.set_xlim(25, 41)
ax.set_xlabel("Validation 3D RMSE (km), 20 objects — lower is better")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig("fig_val.png", dpi=200)
plt.close(fig)
print("ok val")
