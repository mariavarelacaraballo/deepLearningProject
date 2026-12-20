"""Chronos corregido (copia de scripts/chronos_experiments.py de Elsa con tres arreglos).

Arreglos respecto al original:
1. Indice -> fecha. `pairs["i"]` es el numero de TLE del objeto, no la fila de la serie diaria.
   Ahora el contexto se corta por FECHA: dias anteriores al dia del TLE ancla + el residuo del
   propio TLE ancla como ultimo valor (nada posterior a t_i).
2. Sin fuga a validacion. Al entrenar, la ventana objetivo (dias siguientes al ancla) se corta en
   el ultimo dia del bloque de train (20 dic 2024): los dias posteriores van como NaN y Chronos los
   ignora en la loss.
3. Del pronostico al error de Δt dias. El residuo diario no es el error a Δt dias. Chronos
   pronostica los proximos 7 residuos diarios (mediana de las muestras) y una capa lineal
   (ridge, una por componente y horizonte, ajustada SOLO con train) los convierte en el error a
   Δt dias. Se informa tambien el mapeo original (valor en el paso Δt x y_std) como referencia.

Uso (GPU en Kaggle/Colab, o CPU para zero-shot):
    pip install chronos-forecasting peft
    python scripts/chronos_fixed.py --model amazon/chronos-t5-small               # zero-shot
    python scripts/chronos_fixed.py --model amazon/chronos-t5-small --lora 64 --data-frac 0.1 --epochs 3
Escribe una fila por experimento en results_chronos_fixed.csv (val y test).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from chronos import ChronosPipeline

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
H = 7                                   # horizonte maximo (dias)
COMP = ["resR", "resT", "resN"]
TRAIN_END = pd.Timestamp("2024-12-20")  # ultimo dia del bloque de train (baselines.json)

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="amazon/chronos-t5-small")
ap.add_argument("--context", type=int, default=64)
ap.add_argument("--lora", type=int, default=0, help="rango LoRA; 0 = zero-shot")
ap.add_argument("--full-ft", action="store_true")
ap.add_argument("--data-frac", type=float, default=1.0)
ap.add_argument("--epochs", type=int, default=3)
ap.add_argument("--lr", type=float, default=None)
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--samples", type=int, default=20)
ap.add_argument("--calib-anchors", type=int, default=4000, help="anclas de train para ajustar el mapeo")
ap.add_argument("--name", default=None)
ap.add_argument("--out", default=str(ROOT / "results_chronos_fixed.csv"))
args = ap.parse_args()
device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0); np.random.seed(0)

# ---------------------------------------------------------------- datos
pairs = pd.read_parquet(PROC / "pairs.parquet")
pairs = pairs[pairs["split"].isin(["train", "val", "test"])].copy()
tles = pd.read_parquet(PROC / "tles_clean.parquet")
tles["epoch"] = pd.to_datetime(tles["epoch"])
daily = pd.read_parquet(PROC / "chronos_daily_series.parquet")
daily["date"] = pd.to_datetime(daily["date"])
norm = json.loads((PROC / "normalization.json").read_text())
y_std = np.array(norm["y_std"], dtype=np.float32)

series = {n: g.set_index("date")[COMP].sort_index() for n, g in daily.groupby("norad")}
tle_idx = tles.set_index(["norad", "k"])

def contexto(norad, i, L):
    """Ultimos L valores diarios ANTES del dia del TLE ancla + el residuo del propio TLE ancla."""
    t = tle_idx.loc[(norad, i)]
    dia = t["epoch"].floor("D")
    s = series[norad]
    previo = s[s.index < dia].iloc[-(L - 1):].to_numpy(np.float32)
    propio = t[COMP].to_numpy(np.float32)[None, :]
    return np.vstack([previo, propio]), dia               # (<=L, 3)

def objetivo(norad, dia, pred_len):
    """Residuos diarios de los dias siguientes al ancla; NaN despues del fin de train (sin fuga)."""
    s = series[norad]
    fut = s[(s.index > dia)].iloc[:pred_len]
    v = fut.to_numpy(np.float32).copy()
    v[fut.index > TRAIN_END] = np.nan
    if len(v) < pred_len:
        v = np.vstack([v, np.full((pred_len - len(v), 3), np.nan, np.float32)])
    return v

anclas = pairs[["norad", "i", "split"]].drop_duplicates(["norad", "i"]).reset_index(drop=True)
print("anclas:", anclas["split"].value_counts().to_dict())

# ---------------------------------------------------------------- modelo
pipe = ChronosPipeline.from_pretrained(args.model, device_map=device,
                                       torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32)
nombre = args.name or (args.model.split("/")[-1] + ("_fullFT" if args.full_ft else f"_LoRA_r{args.lora}" if args.lora else "_zeroshot")
                       + (f"_data{int(args.data_frac * 100)}" if args.data_frac < 1 else ""))

seg_epoca = 0.0
if args.lora or args.full_ft:
    from peft import LoraConfig, TaskType, get_peft_model
    if args.lora:
        cfg = LoraConfig(task_type=TaskType.SEQ_2_SEQ_LM, r=args.lora, lora_alpha=2 * args.lora,
                         lora_dropout=0.05, target_modules=["q", "v"])
        pipe.model.model = get_peft_model(pipe.model.model, cfg)
    lr = args.lr or (1e-3 if args.lora else 1e-4)
    pred_len = pipe.model.config.prediction_length
    tr = anclas[anclas["split"] == "train"]
    if args.data_frac < 1:
        tr = tr.sample(frac=args.data_frac, random_state=42)
    muestras = []
    for n, i in zip(tr["norad"], tr["i"]):
        c, dia = contexto(n, i, args.context)
        o = objetivo(n, dia, pred_len)
        for k in range(3):
            muestras.append((c[:, k], o[:, k]))
    print(f"fine-tuning con {len(muestras)} ventanas (lr {lr})")
    model = pipe.model.model
    model.float() if device == "cpu" else None
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    model.train(); t0 = time.time()
    for ep in range(args.epochs):
        orden = np.random.permutation(len(muestras)); tot = 0
        for b in range(0, len(orden), args.batch):
            lote = [muestras[j] for j in orden[b:b + args.batch]]
            Lc = max(len(c) for c, _ in lote)
            ctx = torch.tensor(np.stack([np.concatenate([np.full(Lc - len(c), np.nan, np.float32), c]) for c, _ in lote]))
            tgt = torch.tensor(np.stack([o for _, o in lote]))
            ids, att, scale = pipe.tokenizer.context_input_transform(ctx)
            lab, lmask = pipe.tokenizer.label_input_transform(tgt, scale)
            lab[lmask == 0] = -100
            loss = model(input_ids=ids.to(device), attention_mask=att.to(device), labels=lab.to(device)).loss
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item()
        print(f"  epoca {ep + 1}/{args.epochs}: loss {tot / (len(orden) / args.batch):.4f}")
    seg_epoca = (time.time() - t0) / args.epochs
    model.eval()

# ---------------------------------------------------------------- pronostico de 7 dias por ancla
@torch.no_grad()
def pronosticar(df, bs=64):
    """Mediana de las muestras de los proximos H residuos diarios: (n_anclas, 3, H)."""
    ctxs = []
    for n, i in zip(df["norad"], df["i"]):
        c, _ = contexto(n, i, args.context)
        ctxs += [torch.tensor(c[:, k]) for k in range(3)]
    out = []
    for b in range(0, len(ctxs), bs):
        f = pipe.predict(ctxs[b:b + bs], prediction_length=H, num_samples=args.samples)
        out.append(f.float().median(dim=1).values)
    return torch.cat(out).numpy().reshape(len(df), 3, H)

t0 = time.time()
cal = anclas[anclas["split"] == "train"]
if len(cal) > args.calib_anchors:
    cal = cal.sample(args.calib_anchors, random_state=0)
usar = pd.concat([cal, anclas[anclas["split"].isin(["val", "test"])]]).reset_index(drop=True)
F = pronosticar(usar)
ms_ancla = 1000 * (time.time() - t0) / len(usar)
fc = {(n, i): F[k] for k, (n, i) in enumerate(zip(usar["norad"], usar["i"]))}

def features(df):
    X = np.zeros((len(df), 3, H), np.float32)
    for r, (n, i, d) in enumerate(zip(df["norad"], df["i"], df["dt_bin"])):
        X[r, :, :d] = fc[(n, i)][:, :d]
    return X

# ---------------------------------------------------------------- mapeo a error de Δt dias
cal_pairs = pairs.merge(cal[["norad", "i"]], on=["norad", "i"])
Xc, Yc = features(cal_pairs), cal_pairs[["eR", "eT", "eN"]].to_numpy()
W = {}
for c in range(3):
    for d in range(1, H + 1):
        m = (cal_pairs["dt_bin"] == d).to_numpy()
        A = Xc[m, c, :d]; y = Yc[m, c]
        W[(c, d)] = np.linalg.solve(A.T @ A + 1e-3 * np.eye(d), A.T @ y)    # ridge sin intercepto

def predecir(df, modo):
    X = features(df); P = np.zeros((len(df), 3))
    for r, d in enumerate(df["dt_bin"]):
        for c in range(3):
            P[r, c] = X[r, c, :d] @ W[(c, d)] if modo == "calibrado" else X[r, c, d - 1] * y_std[c]
    return P

def metricas(P, df):
    E = df[["eR", "eT", "eN"]].to_numpy(); res = E - P
    sin = (df["norad"] != 56755).to_numpy()
    m = {"3D_RMSE": np.sqrt((res ** 2).sum(1).mean()), "R_RMSE": np.sqrt((res[:, 0] ** 2).mean()),
         "T_RMSE": np.sqrt((res[:, 1] ** 2).mean()), "N_RMSE": np.sqrt((res[:, 2] ** 2).mean()),
         "3D_RMSE_sin56755": np.sqrt((res[sin] ** 2).sum(1).mean()),
         "T_median_abs": np.median(np.abs(res[:, 1]))}
    for d in range(1, H + 1):                      # RMSE 3D por horizonte (dias)
        k = (df["dt_bin"] == d).to_numpy()
        m[f"dt{d}"] = np.sqrt((res[k] ** 2).sum(1).mean())
    return m

filas = []
for split in ["val", "test"]:
    df = pairs[pairs["split"] == split]
    filas.append({"Experiment": "Plain_SGP4", "split": split, **metricas(np.zeros((len(df), 3)), df)})
    for modo in ["original", "calibrado"]:
        filas.append({"Experiment": f"{nombre}_{modo}", "split": split, **metricas(predecir(df, modo), df),
                      "Infer_ms_per_anchor": ms_ancla, "Sec_per_Epoch": seg_epoca})
# predicciones por par del test (para comparar con otros modelos par a par)
dft = pairs[pairs["split"] == "test"]
Pt = predecir(dft, "calibrado")
pd.DataFrame({"pair_idx": dft.index, "pred_R_km": Pt[:, 0], "pred_T_km": Pt[:, 1], "pred_N_km": Pt[:, 2]}).to_csv(
    Path(args.out).with_name(f"pred_test_{nombre}.csv"), index=False)
res = pd.DataFrame(filas)
print(res.round(3).to_string(index=False))
out = Path(args.out)
prev = pd.read_csv(out) if out.exists() else pd.DataFrame()
pd.concat([prev, res]).drop_duplicates(["Experiment", "split"], keep="last").to_csv(out, index=False)
print("guardado en", out)
