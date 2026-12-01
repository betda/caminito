#@title 📚 Librería completa (no hace falta tocarla)
#!/usr/bin/env python3
"""
flowseg.py v2.5 — suite tipo paper para "tiempo = profundidad" (el caminito) en segmentación con
varios anotadores, contra el estado del arte de segmentación estocástica.

Idea a probar: un tronco U-Net calcula features UNA vez; en cada sitio del decoder una cabeza
pequeña da un paso de flow matching sobre la máscara (estado de 1 canal a resolución completa).
Cada muestra extra solo repite las cabezas, así que muestrear es casi gratis.

Métodos (todos sobre el MISMO tronco U-Net, mismo optimizador, EMA y selección por GED de validación):
  cam            caminito (nuestro). placement: dec | late | junction | encdec | enc ; local: entrenamiento por tramos
                 controles del mecanismo (v2.4): d0rep (todas las cabezas sobre la salida final del decoder, con
                 share=True una sola cabeza compartida, tipo DDP) y decrev (los mismos sitios en orden inverso)
  fm             flow matching condicional estándar: la U-Net completa se itera T pasos
  flowssn        Flow-SSN continuo (De Sousa Ribeiro et al., ICCV 2025): prior U-Net + red de flujo chica (ODE)
  ssn            Stochastic Segmentation Networks (Monteiro et al., NeurIPS 2020), rango 10
  prob_unet      Probabilistic U-Net (Kohl et al., NeurIPS 2018)
  unet           U-Net determinista (BCE contra el promedio de anotadores)

Datasets (todos con varios anotadores por imagen, descarga automática):
  lidc      LIDC-IDRI, versión estándar (pickle de Knegt, split PHiSeg 64/16/20 por serie), 4 radiólogos, 128x128
  refuge    REFUGE-MultiRater (copa óptica), 7 oftalmólogos, recorte centrado en el disco
  ima       IMA++ (ISIC MultiAnnot++), dermatoscopía, 2-5 anotadores, splits oficiales
  synth     sintético controlado (control de cordura)
  lidc_hpu  respaldo de LIDC (recortes de DeepMind) si el pickle estándar no se puede descargar

Todo es reanudable: checkpoints atómicos, resultados por variante y una cola que salta lo terminado.
Desde la v2.2, run_parallel corre varios experimentos a la vez en la misma GPU (procesos separados) hasta llenarla, y
los costos (latencia, it/s, memoria) se miden aparte, aislados, una vez por tipo de GPU.

v2.4.1 (solo análisis; entrenamiento y evaluación idénticos a la v2.4): la lectura del mecanismo cuenta solo los
datasets donde se corrieron controles (antes un dataset con solo cabezas de 16 canales hacía decir "Orden: no se
sostiene" aunque el orden ganara en todos), dice dónde gana cada control cuando el resultado es mixto, y la tabla
LaTeX del mecanismo explica bien la marca † y omite datasets sin controles.

v2.4.2 (solo análisis; entrenamiento y evaluación idénticos a la v2.4): figuras también en inglés para el paper
(analisis/figs_en, PNG y PDF), con etiquetas que no se enciman y la U-Net determinista marcada al borde cuando se
sale del rango; y check_flowssn_official(), que mide el costo del Flow-SSN oficial con su propio código y lo compara
con la tabla 6 de su artículo y con nuestra reimplementación (analisis/costo_flowssn.md).

v2.4.3: análisis SECUNDARIO, no pre-registrado (la idea salió de la figura de REFUGE): por dataset se elige con
validación entre el entrenamiento global (el principal) y el local por tramos, cada uno con k = 1, 2, 4 u 8, y la
configuración elegida se compara contra los demás métodos (analisis/secundario_entrenamiento.md). Para eso las
corridas locales se re-evalúan con k = 8 sin reentrenar (missing_queue(..., k8_methods=("cam_dec", "cam_dec_local"))).
archive_runs() aparta una corrida a <root>/archivo para volver a entrenarla (p. ej. la que empezó en otra GPU).

v2.5 (lo que pidió la revisión crítica del manuscrito; el entrenamiento y la evaluación de lo ya corrido no cambian):
- prepare_groups(): identificadores de grupo de cada imagen de prueba (serie de TC en LIDC, paciente en los recortes
  HPU e IMA++), verificados contra los .npz ya procesados. El análisis agrega IC 95% por bootstrap de GRUPOS (las
  imágenes de un mismo paciente o serie no son independientes), Wilcoxon sobre las medias por grupo con Holm, y un
  bootstrap jerárquico que además remuestrea semillas (analisis/estadistica_grupos.md).
- T de FM y Flow-SSN elegido en validación con la misma regla que la k del caminito: cada corrida guarda el GED de
  validación con cada T que se evalúa en prueba (val_T.json, sin reentrenar) y el análisis compara contra el T
  elegido (analisis/pasos_baselines.md).
- La cabeza compartida sobre d0 (tipo DDP) también en los recortes HPU e IMA++ (missing_queue(ddp=True)).
- fig_qualitative(): figura cualitativa con el k elegido en validación (figs_en/<ds>_8_qualitative.png y .pdf).
- La lectura del mecanismo cuenta cada control solo en los datasets donde se corrió y advierte que el orden inverso
  también deja el último paso (el que fija la máscara) a la cabeza de 16×16.

v2.5.1 (solo análisis, en CPU; no entrena ni re-evalúa nada): ima_sensitivity() repite en IMA++ las comparaciones
de claims.md, estadistica_grupos.md y mecanismo.md sin las imágenes de prueba cuyo paciente o lesión también está en
entrenamiento o validación (la partición oficial de IMA++ no se hizo por paciente). Mismas pruebas, mismas familias
de Holm y mismas reglas; solo cambia qué imágenes de prueba entran (analisis/sensibilidad_ima.md).
"""
import copy
import csv
import glob
import io
import json
import math
import os
import pickle
import re
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import traceback
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

__version__ = "2.5.1"

# ============================================================================ dispositivo y precisión
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # menos fragmentación de memoria
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if DEV.type == "cuda":
    _CC = torch.cuda.get_device_capability()[0]
    AMP_DTYPE = torch.bfloat16 if _CC >= 8 else torch.float16  # T4 (7.5) -> float16 + GradScaler
    AMP_ON = True
    USE_SCALER = AMP_DTYPE == torch.float16
    torch.backends.cudnn.benchmark = True
else:
    AMP_DTYPE = torch.bfloat16
    AMP_ON = os.environ.get("FLOWSEG_CPU_BF16", "0") == "1"
    USE_SCALER = False

_FORCE_FP32 = [False]  # se activa por experimento si float16 se vuelve inestable


def amp():
    return torch.autocast(device_type=DEV.type, dtype=AMP_DTYPE, enabled=AMP_ON and not _FORCE_FP32[0])


def no_amp():
    return torch.autocast(device_type=DEV.type, enabled=False)


def sync():
    if DEV.type == "cuda":
        torch.cuda.synchronize()


def env_info():
    s = f"flowseg {__version__} | torch {torch.__version__} | dispositivo: {DEV}"
    if DEV.type == "cuda":
        s += f" ({torch.cuda.get_device_name()}, precisión {str(AMP_DTYPE).replace('torch.', '')})"
    return s


# ============================================================================ utilidades de archivos
UA = {"User-Agent": f"flowseg/{__version__} (research; python-urllib)"}


def _atomic_savez(path, **arrays):
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def _atomic_json(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=_json_default)
    os.replace(tmp, path)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, tuple)):
        return list(o)
    return str(o)


def _pack(A):
    return np.packbits(np.asarray(A).astype(bool), axis=-1)


# ============================================================================ modo trabajador (varios a la vez)
# Cuando run_parallel lanza un experimento en un proceso aparte, ese proceso deja su estado en un archivo local
# (lo lee el monitor) y, si recibe SIGTERM, guarda su checkpoint y termina limpio.
class Interrupted(Exception):
    """Se pidió detener este proceso (SIGTERM): se guardó lo necesario para reanudar."""


_STOP = [False]
_STATUS = dict(path=None, last=0.0, data={})


def _check_stop():
    if _STOP[0]:
        raise Interrupted()


def report(force=False, **kw):
    """Estado del trabajador (fase, iteración, memoria...) para el monitor. Sin efecto fuera del modo trabajador."""
    if not _STATUS["path"]:
        return
    _STATUS["data"].update(kw)
    now = time.time()
    if not force and now - _STATUS["last"] < 5:
        return
    _STATUS["last"] = now
    d = dict(_STATUS["data"], t=now, pid=os.getpid())
    if DEV.type == "cuda":
        try:
            cur = torch.cuda.memory_reserved() / 2 ** 20
            _STATUS["maxmem"] = max(_STATUS.get("maxmem", 0.0), cur, torch.cuda.max_memory_reserved() / 2 ** 20)
            d["mem_mb"], d["max_mem_mb"] = cur, _STATUS["maxmem"]
        except Exception:  # noqa: BLE001
            pass
    try:
        _atomic_json(d, _STATUS["path"])
    except Exception:  # noqa: BLE001
        pass


def _http_get(url, timeout=60):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def _download(url, dst, tries=4, quiet=False):
    """Descarga con reintentos a un .part y renombra al terminar (nunca deja archivos a medias).
    Si `url` es una ruta local, la copia."""
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        return dst
    os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
    if os.path.exists(url):
        shutil.copy(url, dst)
        return dst
    last = None
    for k in range(tries):
        tmp = dst + ".part"
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
                total = int(r.headers.get("Content-Length") or 0)
                done, t_last = 0, time.time()
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
                    done += len(chunk)
                    if not quiet and time.time() - t_last > 15:
                        t_last = time.time()
                        pct = f"{100 * done / total:.0f}%" if total else f"{done / 1e6:.0f} MB"
                        print(f"   {os.path.basename(dst)}: {pct}", flush=True)
            if total and done != total:
                raise IOError(f"descarga incompleta ({done} de {total} bytes)")
            os.replace(tmp, dst)
            return dst
        except Exception as e:  # noqa: BLE001
            last = e
            if not quiet:
                print(f"   intento {k + 1} de descarga falló: {e}", flush=True)
            time.sleep(3 * (k + 1))
    raise RuntimeError(f"No se pudo descargar {url}: {last}")


def _ensure_pkg(mod, pip_name=None):
    try:
        return __import__(mod)
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", pip_name or mod], check=True)
        import importlib
        importlib.invalidate_caches()  # para que Python vea el paquete recién instalado
        return __import__(mod)


def _find(dirs, patterns):
    for d in dirs:
        if not d or not os.path.isdir(d):
            continue
        for p in patterns:
            hits = sorted(glob.glob(os.path.join(d, "**", p), recursive=True))
            hits = [h for h in hits if not h.endswith(".part")]
            if hits:
                return hits
    return []


def _save_dataset(out, meta, splits):
    """splits: {"tr"|"va"|"te": (X [N,C,H,W] uint8|float16, A bool [N,Amax,H,W], n uint8 [N], D bool [N,H,W] o None)}"""
    arrays = {"meta": np.array(json.dumps(meta))}
    for s, (X, A, n, D) in splits.items():
        arrays[f"x_{s}"] = X
        arrays[f"a_{s}"] = _pack(A)
        arrays[f"n_{s}"] = np.asarray(n, np.uint8)
        if D is not None:
            arrays[f"d_{s}"] = _pack(D)
    _atomic_savez(out, **arrays)
    return out


def _resize_img(a, size):
    """a: uint8 [H,W,3] o [H,W] -> uint8 [size,size,(3)] con bicúbica (antialias)."""
    from PIL import Image
    return np.asarray(Image.fromarray(a).resize((size, size), Image.BICUBIC))


def _resize_mask(m, size):
    """Máscara binaria -> promedio por área (BOX) y umbral 0.5: preserva bien objetos chicos."""
    from PIL import Image
    im = Image.fromarray(m.astype(np.float32), mode="F").resize((size, size), Image.BOX)
    return np.asarray(im) >= 0.5


def _binarize(a):
    a = np.asarray(a)
    if a.ndim == 3:
        a = a[..., 0]
    thr = 0.5 if a.max() <= 1 else 127
    return a > thr


# ============================================================================ datos sintéticos
TAUS = [0.30, 0.40, 0.50, 0.60]    # contraste mínimo para que cada anotador "vea" la lesión
LEVELS = [0.30, 0.45, 0.60, 0.75]  # nivel del perfil donde cada anotador traza el borde


def make_synth(n, seed, H=64):
    """Lesiones dentro de un órgano (solo visible por su borde) y señuelos idénticos fuera; 4 anotadores."""
    rng = np.random.default_rng(seed)
    g = torch.Generator().manual_seed(seed)
    yy, xx = np.mgrid[0:H, 0:H].astype(np.float32)
    low = torch.randn(n, 1, 6, 6, generator=g)
    bg = F.interpolate(low, size=(H, H), mode="bicubic", align_corners=False)[:, 0].numpy() * 0.25
    imgs = np.zeros((n, H, H), np.float32)
    anns = np.zeros((n, 4, H, H), np.uint8)
    decoys = np.zeros((n, H, H), np.uint8)
    for i in range(n):
        cx, cy = rng.uniform(16, 48, 2) * (H / 64)
        a = rng.uniform(12, 20) * (H / 64)
        b = rng.uniform(10, min(a, 17 * H / 64))
        th = rng.uniform(0, np.pi)
        ct, st = np.cos(th), np.sin(th)
        u = (xx - cx) * ct + (yy - cy) * st
        v = -(xx - cx) * st + (yy - cy) * ct
        rho = np.sqrt((u / a) ** 2 + (v / b) ** 2)
        img = bg[i] + 0.6 * np.exp(-0.5 * ((rho - 1.0) * np.sqrt(a * b)) ** 2)
        placed = []

        def try_place(inside):
            for _ in range(200):
                R = rng.uniform(2.5, 6.0)
                x, y = rng.uniform(R + 1, H - R - 1, 2)
                uu = (x - cx) * ct + (y - cy) * st
                vv = -(x - cx) * st + (y - cy) * ct
                r0 = math.sqrt((uu / a) ** 2 + (vv / b) ** 2)
                margin = R + 2.5
                if inside and (1 - r0) * b <= margin:
                    continue
                if (not inside) and (r0 - 1) * b <= margin:
                    continue
                if any(math.hypot(x - px, y - py) < R + pR + 3 for px, py, pR in placed):
                    continue
                placed.append((x, y, R))
                return (x, y, R)
            return None

        objs = []
        for _ in range(rng.choice(4, p=[0.10, 0.40, 0.35, 0.15])):
            p = try_place(True)
            if p:
                objs.append((p, True))
        for _ in range(rng.choice(4, p=[0.15, 0.35, 0.35, 0.15])):
            p = try_place(False)
            if p:
                objs.append((p, False))
        for (x, y, R), inside in objs:
            s = rng.uniform(0.8, 1.6)
            c = rng.uniform(0.2, 0.9)
            prof = 1.0 / (1.0 + np.exp(-(R - np.hypot(xx - x, yy - y)) / s))
            img += c * prof
            if inside:
                for k in range(4):
                    if c >= TAUS[k]:
                        anns[i, k] |= (prof >= LEVELS[k]).astype(np.uint8)
            else:
                decoys[i] |= (prof >= 0.3).astype(np.uint8)
        img += rng.normal(0, 0.10, (H, H))
        imgs[i] = img
    return imgs, anns, decoys


def prepare_synth(data_dir, n_train=16000, n_val=512, n_test=1024, H=64, **_):
    out = os.path.join(data_dir, "synth.npz")
    if os.path.exists(out):
        return out
    os.makedirs(data_dir, exist_ok=True)
    print("Generando datos sintéticos (≈1-2 min)...", flush=True)
    splits = {}
    for s, n, seed in (("tr", n_train, 1), ("va", n_val, 3), ("te", n_test, 2)):
        X, A, D = make_synth(n, seed, H)
        splits[s] = (X[:, None].astype(np.float16), A.astype(bool), np.full(n, 4, np.uint8), D.astype(bool))
    meta = dict(name="synth", C=1, H=H, W=H, Amax=4, variant="synth", aug="d4", version=__version__,
                source="generador sintético (lesiones + señuelos), semillas 1/3/2",
                sizes={s: int(v[0].shape[0]) for s, v in splits.items()})
    return _save_dataset(out, meta, splits)


# ============================================================================ LIDC-IDRI (versión estándar)
# Pickle de S. Knegt (Probabilistic-Unet-Pytorch): 15,096 cortes 128x128 con 4 radiólogos. Es la versión que usan
# PHiSeg, SSN y Flow-SSN. Split como el código de PHiSeg/Flow-SSN: 20% de las series a prueba y 20% del resto a
# validación (64/16/20), pero con semilla fija para que sea reproducible.
LIDC_PICKLE_FOLDER = os.environ.get(
    "FLOWSEG_LIDC_FOLDER", "https://drive.google.com/drive/folders/1xKfKCQo8qa6SAr3u7qWNtQjIphIrvmd5")
# Respaldo: recortes 2D de DeepMind (HPU-Net, Kohl et al. 2019; CC BY 3.0). Otra versión: va como dataset aparte.
LIDC_HPU_URL = os.environ.get("FLOWSEG_LIDC_URL", "https://storage.googleapis.com/hpunet-data/lidc_crops/{split}.tar.gz")


_PICKLE_STUBS = {}


def _pickle_stub(module, name):
    """Clase sustituta para objetos de pydicom guardados en el pickle (UID, DSfloat, IS, MultiValue...): conserva su
    valor como str/float/int/list. Solo se usa si pydicom no se puede instalar."""
    key = (module, name)
    if key not in _PICKLE_STUBS:
        low = name.lower()
        base = (float if low.startswith("ds") else int if low in ("is", "isfinite") else list if "multivalue" in low
                else str if ("uid" in low or "name" in low or low in ("str", "text")) else object)

        def setstate(self, st):
            if isinstance(st, dict):
                self.__dict__.update(st)
            elif isinstance(st, tuple) and len(st) == 2 and isinstance(st[1], dict):
                self.__dict__.update(st[1])

        attrs = dict(__module__=module, __setstate__=setstate)
        if base is object:
            attrs["__new__"] = lambda cls, *a, **k: object.__new__(cls)
            attrs["__init__"] = lambda self, *a, **k: None
        _PICKLE_STUBS[key] = type(name, (base,), attrs)
    return _PICKLE_STUBS[key]


class _StubUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.split(".")[0] == "pydicom":
            return _pickle_stub(module, name)
        return super().find_class(module, name)


def _read_big_pickle(path):
    max_bytes = 2 ** 31 - 1  # macOS/py no leen más de 2 GB de una vez
    buf = bytearray(0)
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        for _ in range(0, size, max_bytes):
            buf += f.read(max_bytes)
    try:
        return pickle.loads(buf)
    except ModuleNotFoundError as e:  # el pickle de LIDC guarda objetos de pydicom (p. ej., el UID de la serie)
        if (e.name or "").split(".")[0] != "pydicom":
            raise
    print("   el pickle usa pydicom: lo instalo...", flush=True)
    try:
        _ensure_pkg("pydicom")
        import importlib
        importlib.invalidate_caches()
        return pickle.loads(buf)
    except Exception as e:  # noqa: BLE001 — sin pydicom: se leen esos objetos como texto/números
        print(f"   (no pude usar pydicom: {e!r}; leo esos campos como texto/números)", flush=True)
        return _StubUnpickler(io.BytesIO(bytes(buf))).load()


def _fit(a, size):
    """Recorta al centro o rellena con ceros hasta size x size."""
    a = np.asarray(a)
    h, w = a.shape[-2:]
    out = np.zeros(a.shape[:-2] + (size, size), a.dtype)
    sh, sw = min(h, size), min(w, size)
    t0, l0 = (h - sh) // 2, (w - sw) // 2
    t1, l1 = (size - sh) // 2, (size - sw) // 2
    out[..., t1:t1 + sh, l1:l1 + sw] = a[..., t0:t0 + sh, l0:l0 + sw]
    return out


def lidc_split_series(series, seed=0):
    """Split por serie (paciente/estudio) como PHiSeg: test = ceil(20%), val = ceil(20% del resto)."""
    uniq = np.array(sorted(set(series)))
    uniq = uniq[np.random.RandomState(seed).permutation(len(uniq))]
    n_te = int(math.ceil(0.2 * len(uniq)))
    rest = uniq[n_te:]
    n_va = int(math.ceil(0.2 * len(rest)))
    return {"te": set(uniq[:n_te]), "va": set(rest[:n_va]), "tr": set(rest[n_va:])}


def _lidc_from_pickles(paths, size=128, split_seed=0):
    data = {}
    for p in paths:
        print(f"   leyendo {os.path.basename(p)} ({os.path.getsize(p) / 1e6:.0f} MB)...", flush=True)
        data.update(_read_big_pickle(p))
    keys = sorted(data.keys(), key=str)
    series = [str(data[k]["series_uid"]) for k in keys]
    part = lidc_split_series(series, split_seed)
    splits, lo, hi = {}, np.inf, -np.inf
    for s in ("tr", "va", "te"):
        ks = [k for k, sid in zip(keys, series) if sid in part[s]]
        X = np.stack([_fit(np.asarray(data[k]["image"], np.float32), size) for k in ks])[:, None]
        lo, hi = min(lo, float(X.min())), max(hi, float(X.max()))
        A, n = [], []
        for k in ks:
            ms = [(np.asarray(m) > 0) for m in list(data[k]["masks"])[:4]]
            n.append(len(ms))
            ms += [np.zeros_like(ms[0])] * (4 - len(ms))
            A.append(np.stack([_fit(m, size) for m in ms]))
        splits[s] = (X.astype(np.float16), np.stack(A), np.array(n, np.uint8), None)
        print(f"   {s}: {len(ks)} cortes de {len(part[s])} series", flush=True)
    del data
    print(f"   rango de intensidades: [{lo:.3f}, {hi:.3f}]", flush=True)
    return splits


def prepare_lidc(data_dir, raw_dir="/content/raw", size=128, split_seed=0, **_):
    out = os.path.join(data_dir, "lidc.npz")
    if os.path.exists(out):
        return out
    os.makedirs(data_dir, exist_ok=True)
    search = [os.environ.get("FLOWSEG_LIDC_PICKLE_DIR"), os.path.join(data_dir, "raw"), raw_dir]
    pick = _find(search, ["*.pickle", "*.pkl"])
    if not pick:
        pdir = os.path.join(raw_dir, "lidc_pickle")
        os.makedirs(pdir, exist_ok=True)
        print("Descargando el pickle estándar de LIDC (Knegt, Google Drive, ≈3.4 GB, una sola vez)...", flush=True)
        try:
            gdown = _ensure_pkg("gdown")
            gdown.download_folder(url=LIDC_PICKLE_FOLDER, output=pdir, quiet=False, remaining_ok=True)
        except Exception as e:  # noqa: BLE001
            print(f"   gdown falló: {e}", flush=True)
        pick = _find([pdir], ["*.pickle", "*.pkl"])
    if not pick:
        raise RuntimeError(
            "No pude descargar el pickle de LIDC desde Google Drive (suele pasar cuando Drive limita las descargas "
            f"de un archivo popular). Opciones: (1) bájalo a mano de {LIDC_PICKLE_FOLDER} y súbelo a "
            f"{os.path.join(data_dir, 'raw')}/ ; (2) vuelve a intentar más tarde. Mientras tanto se usará 'lidc_hpu'.")
    splits = _lidc_from_pickles(pick, size, split_seed)
    meta = dict(name="lidc", C=1, H=size, W=size, Amax=4, variant="knegt_phiseg_split", aug="d4",
                version=__version__, split_seed=split_seed,
                source="pickle de S. Knegt (15,096 cortes), split por serie 64/16/20 como PHiSeg/Flow-SSN",
                sizes={s: int(v[0].shape[0]) for s, v in splits.items()})
    _save_dataset(out, meta, splits)
    print(f"LIDC listo: {out}", flush=True)
    return out


def _extract(tgz, dst):
    with tarfile.open(tgz) as tf:
        try:
            tf.extractall(dst, filter="data")
        except TypeError:  # Python < 3.12
            tf.extractall(dst)


def _read_png(path):
    from PIL import Image
    with Image.open(path) as im:
        mode = im.mode
        a = np.array(im)
    if a.ndim == 3:
        a = a[..., 0]
    a = a.astype(np.float32)
    if mode.startswith("I;16") or mode == "I":
        a /= 65535.0
    elif mode != "1" and mode != "F":
        a /= 255.0
    return a


def _lidc_hpu_split(root, split, size, return_paths=False):
    paths = []
    for p in (os.path.join(root, split, "images", "**", "*.png"), os.path.join(root, "**", split, "images", "**", "*.png")):
        paths = sorted(glob.glob(p, recursive=True))
        if paths:
            break
    if not paths:
        raise FileNotFoundError(f"No encontré imágenes de '{split}' dentro de {root}")
    sep_img, sep_gt = f"{os.sep}images{os.sep}", f"{os.sep}gt{os.sep}"
    X, A, kept, skipped = [], [], [], 0
    for p in paths:
        head, tail = p.rsplit(sep_img, 1)
        base = head + sep_gt + tail[:-4]
        found = None
        for ks in ((0, 1, 2, 3), (1, 2, 3, 4)):
            cand = [f"{base}_l{k}.png" for k in ks]
            if all(os.path.exists(c) for c in cand):
                found = cand
                break
        if found is None:
            skipped += 1
            continue
        X.append(_fit(_read_png(p), size))
        A.append(np.stack([_fit(_read_png(q) > 0, size) for q in found]))
        kept.append(p)
    if skipped:
        print(f"   ({split}: {skipped} imágenes sin sus 4 anotaciones, omitidas)")
    if return_paths:  # (v2.5) la ruta de cada imagen conservada, en el mismo orden (para saber su paciente)
        return np.stack(X)[:, None].astype(np.float16), np.stack(A), kept
    return np.stack(X)[:, None].astype(np.float16), np.stack(A)


def prepare_lidc_hpu(data_dir, raw_dir="/content/raw", size=128, **_):
    out = os.path.join(data_dir, "lidc_hpu.npz")
    if os.path.exists(out):
        return out
    os.makedirs(data_dir, exist_ok=True)
    work = os.path.join(raw_dir, "lidc_hpu")
    print("Descargando LIDC (recortes de DeepMind, ≈215 MB, una sola vez)...", flush=True)
    splits = {}
    for s, name in (("tr", "train"), ("va", "val"), ("te", "test")):
        url = LIDC_HPU_URL.format(split=name)
        tgz = os.path.join(work, f"{name}.tar.gz")
        try:
            _download(url, tgz)
        except Exception:  # noqa: BLE001
            if url.startswith("https://storage.googleapis.com/") and shutil.which("gsutil"):
                subprocess.run(["gsutil", "-q", "cp", "gs://" + url[len("https://storage.googleapis.com/"):], tgz])
            if not os.path.exists(tgz):
                raise
        ex = os.path.join(work, "x")
        flag = os.path.join(ex, f".{name}_ok")
        if not os.path.exists(flag):
            _extract(tgz, ex)
            open(flag, "w").close()
        X, A = _lidc_hpu_split(ex, name, size)
        splits[s] = (X, A, np.full(len(X), 4, np.uint8), None)
        print(f"   {s}: {len(X)} recortes", flush=True)
    meta = dict(name="lidc_hpu", C=1, H=size, W=size, Amax=4, variant="hpu_crops", aug="d4", version=__version__,
                source="recortes 2D de DeepMind (HPU-Net); NO comparable con números publicados en la versión estándar",
                sizes={s: int(v[0].shape[0]) for s, v in splits.items()})
    return _save_dataset(out, meta, splits)


# ============================================================================ REFUGE-MultiRater
# Hugging Face realslimman/REFUGE-MultiRater (Apache 2.0): 1200 fondos de ojo (400/400/400) con 7 oftalmólogos.
# Estructura esperada (código de Medical-SAM-Adapter): <Split>-400/<id>/<id>.jpg y <id>_seg_cup_{1..7}.png
# (+ _seg_disc_{1..7}.png y la mayoría). El lector es adaptativo y, si no reconoce el zip, imprime su estructura.
REFUGE_REPO, REFUGE_FILE = "realslimman/REFUGE-MultiRater", "REFUGE-Multirater.zip"
_IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
_RX_RATER = {
    "cup": re.compile(r"^(?P<pre>.+?)[_\-. ]*(?:seg[_\-]?)?(?:optic[_\-]?)?cup[_\-]?(?P<r>\d{1,2})(?P<crop>[_\-]?cropped)?$", re.I),
    "disc": re.compile(r"^(?P<pre>.+?)[_\-. ]*(?:seg[_\-]?)?(?:optic[_\-]?)?dis[ck][_\-]?(?P<r>\d{1,2})(?P<crop>[_\-]?cropped)?$", re.I),
}
_NOT_IMAGE = re.compile(r"(seg|cup|dis[ck]|mask|gt|label|major|vote|fused|staple|avg|mean)", re.I)


def _split_hint(path):
    p = path.lower()
    if re.search(r"(^|[/_\- ])test", p):
        return "te"
    if re.search(r"(^|[/_\- ])val", p):
        return "va"
    if re.search(r"(^|[/_\- ])train", p):
        return "tr"
    return None


def refuge_index(names, return_unmatched=False):
    """Agrupa los archivos del zip en ítems {img, cups[], discs[], hint}. Prefiere las versiones sin recortar."""
    masks, images = {}, {}
    for nm in names:
        if nm.endswith("/") or "__MACOSX" in nm or os.path.basename(nm).startswith("."):
            continue
        d, base = os.path.split(nm)
        stem, ext = os.path.splitext(base)
        if ext.lower() not in _IMG_EXT:
            continue
        hit = False
        for kind, rx in _RX_RATER.items():
            m = rx.match(stem)
            if m:
                key = (d, m.group("pre"), bool(m.group("crop")))
                masks.setdefault(key, {"cup": {}, "disc": {}})[kind][int(m.group("r"))] = nm
                hit = True
                break
        if hit or _NOT_IMAGE.search(stem):
            continue
        crop = bool(re.search(r"[_\-]?cropped$", stem, re.I))
        core = re.sub(r"[_\-]?cropped$", "", stem, flags=re.I)
        images[(d, core, crop)] = nm
    by_dir = {}
    for (d, core, crop), nm in images.items():
        by_dir.setdefault((d, crop), []).append(nm)
    items, used = {}, set()
    for (d, pre, crop), mk in masks.items():
        if len(mk["cup"]) < 2:
            continue
        img = images.get((d, pre, crop))
        if img is None:
            cand = by_dir.get((d, crop), [])
            img = cand[0] if len(cand) == 1 else None
        if img is None:
            continue
        key = (d, pre)
        if key in items and not items[key]["crop"]:
            continue  # ya hay versión sin recortar
        items[key] = dict(img=img, crop=crop, hint=_split_hint(d + "/" + pre),
                          cups=[mk["cup"][r] for r in sorted(mk["cup"])],
                          discs=[mk["disc"][r] for r in sorted(mk["disc"])])
    out = [items[k] for k in sorted(items)]
    if return_unmatched:
        used = {it["img"] for it in out}
        return out, sorted(nm for nm in images.values() if nm not in used and not images_crop_dup(nm, used))
    return out


def images_crop_dup(nm, used):
    """True si `nm` es la versión recortada de una imagen que ya se usa (no cuenta como 'sin anotaciones')."""
    stem, ext = os.path.splitext(nm)
    core = re.sub(r"[_\-]?cropped$", "", stem, flags=re.I)
    return core != stem and any(os.path.splitext(u)[0] == core for u in used)


def _crop_box(disc, cup, H, W, factor):
    use = disc if disc is not None and disc.any() else cup
    if use is None or not use.any():
        L = min(H, W)
        return (H - L) // 2, (W - L) // 2, L
    ys, xs = np.nonzero(use)
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    d = max(y1 - y0 + 1, x1 - x0 + 1) * (1 if use is disc else 2)  # la copa mide ≈ la mitad del disco
    L = int(min(max(round(factor * d), 32), min(H, W)))
    cy, cx = (y0 + y1) / 2, (x0 + x1) / 2
    top = int(min(max(round(cy - L / 2), 0), H - L))
    left = int(min(max(round(cx - L / 2), 0), W - L))
    return top, left, L


def _refuge_item(zpath, it, size, factor, local):
    from PIL import Image
    if not hasattr(local, "z"):
        local.z = zipfile.ZipFile(zpath)
    z = local.z

    def read(nm, mode):
        with Image.open(io.BytesIO(z.read(nm))) as im:
            return np.asarray(im.convert(mode))

    img = read(it["img"], "RGB")
    H, W = img.shape[:2]
    flips = 0

    def mask(nm):
        nonlocal flips
        m = _binarize(read(nm, "L"))
        if m.shape != (H, W):
            m = np.asarray(Image.fromarray(m.astype(np.uint8) * 255).resize((W, H), Image.NEAREST)) > 127
        if m.mean() > 0.5:  # la copa es chica: si "primer plano" ocupa más de la mitad, está invertida
            m, flips = ~m, flips + 1
        return m

    cups = [mask(nm) for nm in it["cups"]]
    discs = [mask(nm) for nm in it["discs"]]
    disc_u = np.any(discs, 0) if discs else None
    top, left, L = _crop_box(disc_u, np.any(cups, 0), H, W, factor)
    sl = (slice(top, top + L), slice(left, left + L))
    x = _resize_img(np.ascontiguousarray(img[sl]), size).transpose(2, 0, 1)
    a = np.stack([_resize_mask(c[sl], size) for c in cups])
    return x, a, flips


def prepare_refuge(data_dir, raw_dir="/content/raw", size=128, crop_factor=2.0, split_seed=0, workers=8, **_):
    out = os.path.join(data_dir, "refuge.npz" if size == 128 else f"refuge{size}.npz")
    if os.path.exists(out):
        return out
    os.makedirs(data_dir, exist_ok=True)
    zpath = _find([os.path.join(data_dir, "raw"), raw_dir], ["REFUGE*Multi*rater*.zip", "REFUGE*.zip"])
    zpath = zpath[0] if zpath else None
    if zpath is None:
        src = os.environ.get("FLOWSEG_REFUGE_URL")
        dst = os.path.join(raw_dir, REFUGE_FILE)
        print("Descargando REFUGE-MultiRater de Hugging Face (≈1.5 GB, una sola vez)...", flush=True)
        if src:
            zpath = _download(src, dst)
        else:
            try:
                from huggingface_hub import hf_hub_download
                zpath = hf_hub_download(repo_id=REFUGE_REPO, filename=REFUGE_FILE, repo_type="dataset",
                                        local_dir=raw_dir)
            except Exception as e:  # noqa: BLE001
                print(f"   huggingface_hub falló ({e}); intento la descarga directa", flush=True)
                zpath = _download(f"https://huggingface.co/datasets/{REFUGE_REPO}/resolve/main/{REFUGE_FILE}", dst)
    with zipfile.ZipFile(zpath) as z:
        names = z.namelist()
    items, unmatched = refuge_index(names, return_unmatched=True)
    if len(items) < 5:
        sample = "\n".join(names[:40])
        raise RuntimeError(f"No reconocí la estructura del zip de REFUGE ({len(names)} archivos, {len(items)} ítems "
                           f"válidos). Primeros archivos:\n{sample}\nMándame este mensaje y ajusto el lector.")
    if unmatched:
        print(f"   aviso: {len(unmatched)} imágenes del zip no tienen anotaciones reconocibles y se omiten "
              f"(p. ej. {unmatched[:3]})", flush=True)
    hints = [it["hint"] for it in items]
    rng = np.random.RandomState(split_seed)
    if "tr" in hints and "te" in hints:
        if "va" not in hints:  # solo train/test: 20% del entrenamiento a validación
            tr = [i for i, h in enumerate(hints) if h == "tr"]
            for i in rng.permutation(tr)[:int(round(0.2 * len(tr)))]:
                hints[i] = "va"
        hints = [h or "tr" for h in hints]
        split_note = "splits oficiales del zip"
    else:
        perm = rng.permutation(len(items))
        hints = [None] * len(items)
        for r, i in enumerate(perm):
            hints[i] = "tr" if r < 0.6 * len(items) else ("va" if r < 0.8 * len(items) else "te")
        split_note = "split aleatorio 60/20/20 (el zip no traía splits)"
    print(f"   {len(items)} imágenes con {len(items[0]['cups'])} anotadores de copa ({split_note}); procesando...",
          flush=True)
    local = threading.local()
    with ThreadPoolExecutor(workers) as ex:
        res = list(ex.map(lambda it: _refuge_item(zpath, it, size, crop_factor, local), items))
    flips = sum(r[2] for r in res)
    if flips:
        print(f"   ({flips} máscaras venían invertidas y se corrigieron)", flush=True)
    Amax = max(r[1].shape[0] for r in res)
    splits = {}
    for s in ("tr", "va", "te"):
        idx = [i for i, h in enumerate(hints) if h == s]
        X = np.stack([res[i][0] for i in idx]).astype(np.uint8)
        A = np.zeros((len(idx), Amax, size, size), bool)
        n = np.zeros(len(idx), np.uint8)
        for j, i in enumerate(idx):
            a = res[i][1]
            A[j, :a.shape[0]] = a
            n[j] = a.shape[0]
        splits[s] = (X, A, n, None)
        print(f"   {s}: {len(idx)} imágenes | copa ocupa {100 * A[:, 0].mean():.1f}% del recorte", flush=True)
    meta = dict(name="refuge", C=3, H=size, W=size, Amax=int(Amax), variant=f"cup_disc_crop{crop_factor}",
                aug="flip+affine+color", version=__version__, split_note=split_note, crop_factor=crop_factor,
                source="Hugging Face realslimman/REFUGE-MultiRater; copa óptica; recorte cuadrado centrado en el disco "
                       f"(lado = {crop_factor} x diámetro del disco, unión de anotadores)",
                sizes={s: int(v[0].shape[0]) for s, v in splits.items()})
    _save_dataset(out, meta, splits)
    print(f"REFUGE listo: {out}", flush=True)
    return out


# ============================================================================ IMA++ (ISIC MultiAnnot++)
# Zenodo 14201693 (CC BY-NC-ND 4.0): máscaras + metadatos + splits oficiales del subconjunto multi-anotador
# (1675/240/479). Las imágenes se bajan del ISIC Archive (API pública, miniatura de 256 px; CC-0 / CC-BY-NC).
IMA_URL = os.environ.get("FLOWSEG_IMA_URL", "https://zenodo.org/records/14201693/files/{f}?download=1")
ISIC_API = os.environ.get("FLOWSEG_ISIC_API", "https://api.isic-archive.com/api/v2/")
_ISIC_RX = re.compile(r"ISIC_\d{7}")


def _ima_ids(path):
    with open(path, encoding="utf-8", errors="ignore") as f:
        return sorted(set(_ISIC_RX.findall(f.read())))


def _isic_thumb(isic_id, dst, tries=5):
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        return True
    for k in range(tries):
        try:
            j = json.loads(_http_get(ISIC_API.rstrip("/") + f"/images/{isic_id}/").decode("utf-8"))
            files = j["files"]
            url = (files.get("thumbnail_256") or {}).get("url") or files["full"]["url"]
            _download(url, dst, tries=2, quiet=True)
            return True
        except Exception:  # noqa: BLE001
            time.sleep(1.5 * (k + 1))
    return False


def _ima_item(zpath, members, isic_id, segs, thumb, size, local):
    from PIL import Image
    if not hasattr(local, "z"):
        local.z = zipfile.ZipFile(zpath)
    with Image.open(thumb) as im:
        x = _resize_img(np.asarray(im.convert("RGB")), size).transpose(2, 0, 1)
    A = []
    for sf in segs:
        with Image.open(io.BytesIO(local.z.read(members[sf]))) as im:
            A.append(_resize_mask(_binarize(np.asarray(im.convert("L"))), size))
    return x, np.stack(A)


def prepare_ima(data_dir, raw_dir="/content/raw", size=128, workers=8, split_seed=0, **_):
    out = os.path.join(data_dir, "ima.npz" if size == 128 else f"ima{size}.npz")
    if os.path.exists(out):
        return out
    os.makedirs(data_dir, exist_ok=True)
    rd = os.path.join(raw_dir, "ima")
    os.makedirs(rd, exist_ok=True)
    print("Descargando IMA++ de Zenodo (≈170 MB) y las imágenes del ISIC Archive (una sola vez)...", flush=True)
    files = {}
    for f in ("segs.zip", "seg_metadata_multiannotator_subset.csv", "seg_metadata.csv", "train.csv", "val.csv", "test.csv"):
        try:
            files[f] = _download(IMA_URL.format(f=f), os.path.join(rd, f), quiet=f != "segs.zip")
        except Exception as e:  # noqa: BLE001
            if f in ("segs.zip",):
                raise
            print(f"   (no pude bajar {f}: {e})", flush=True)
    meta_csv = files.get("seg_metadata_multiannotator_subset.csv") or files.get("seg_metadata.csv")
    if meta_csv is None:
        raise RuntimeError("No pude bajar los metadatos de IMA++ de Zenodo.")
    groups = {}
    with open(meta_csv, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            sid, sf, ann = r.get("ISIC_id") or r.get("isic_id"), r.get("seg_filename"), r.get("annotator", "")
            if not sid or not sf or ann in ("ST", "MV") or "_ST_" in sf or "_MV_" in sf:
                continue  # fuera los consensos (STAPLE y voto mayoritario)
            groups.setdefault(sid, []).append((ann, sf))
    groups = {k: [sf for _, sf in sorted(v)][:5] for k, v in groups.items() if len(v) >= 2}
    split_ids = {}
    for s, f in (("tr", "train.csv"), ("va", "val.csv"), ("te", "test.csv")):
        if files.get(f):
            split_ids[s] = [i for i in _ima_ids(files[f]) if i in groups]
    if len(split_ids) == 3 and all(split_ids.values()):
        split_note = "splits oficiales de IMA++ (70/10/20 estratificado)"
    else:
        ids = sorted(groups)
        perm = np.random.RandomState(split_seed).permutation(len(ids))
        split_ids = {"tr": [], "va": [], "te": []}
        for r, i in enumerate(perm):
            split_ids["tr" if r < 0.7 * len(ids) else ("va" if r < 0.8 * len(ids) else "te")].append(ids[i])
        split_note = "split aleatorio 70/10/20 (no encontré los CSV oficiales)"
    all_ids = sorted({i for v in split_ids.values() for i in v})
    tdir = os.path.join(rd, "thumbs")
    os.makedirs(tdir, exist_ok=True)
    todo = [i for i in all_ids if not os.path.exists(os.path.join(tdir, f"{i}.jpg"))]
    if todo:
        print(f"   bajando {len(todo)} imágenes del ISIC Archive...", flush=True)
        with ThreadPoolExecutor(workers) as ex:
            ok = list(ex.map(lambda i: _isic_thumb(i, os.path.join(tdir, f"{i}.jpg")), todo))
        bad = [i for i, o in zip(todo, ok) if not o]
        if len(bad) > 0.05 * len(all_ids):
            raise RuntimeError(f"Fallaron {len(bad)} de {len(all_ids)} imágenes del ISIC Archive; vuelve a correr "
                               "la celda más tarde (lo ya bajado se conserva).")
        if bad:
            print(f"   ({len(bad)} imágenes no se pudieron bajar y se omiten)", flush=True)
    zpath = files["segs.zip"]
    with zipfile.ZipFile(zpath) as z:
        members = {os.path.basename(n): n for n in z.namelist() if n.lower().endswith(".png")}
    local = threading.local()
    splits, Amax = {}, 5
    for s in ("tr", "va", "te"):
        ids = [i for i in split_ids[s] if os.path.exists(os.path.join(tdir, f"{i}.jpg"))
               and all(sf in members for sf in groups[i])]
        with ThreadPoolExecutor(workers) as ex:
            res = list(ex.map(lambda i: _ima_item(zpath, members, i, groups[i], os.path.join(tdir, f"{i}.jpg"),
                                                  size, local), ids))
        X = np.stack([r[0] for r in res]).astype(np.uint8)
        A = np.zeros((len(res), Amax, size, size), bool)
        n = np.zeros(len(res), np.uint8)
        for j, r in enumerate(res):
            A[j, :r[1].shape[0]] = r[1]
            n[j] = r[1].shape[0]
        splits[s] = (X, A, n, None)
        print(f"   {s}: {len(ids)} imágenes | anotadores por imagen: {np.bincount(n, minlength=6)[2:].tolist()} "
              f"(2..5)", flush=True)
    meta = dict(name="ima", C=3, H=size, W=size, Amax=Amax, variant="ima_pp_v1.1_thumb256",
                aug="d4+affine+color", version=__version__, split_note=split_note,
                source="IMA++ (Zenodo 14201693) + imágenes del ISIC Archive (miniatura 256 px); consensos ST/MV excluidos",
                sizes={s: int(v[0].shape[0]) for s, v in splits.items()})
    _save_dataset(out, meta, splits)
    print(f"IMA++ listo: {out}", flush=True)
    return out


PREPARERS = {"synth": prepare_synth, "lidc": prepare_lidc, "lidc_hpu": prepare_lidc_hpu,
             "refuge": prepare_refuge, "ima": prepare_ima}


def prepare_all(names, data_dir, raw_dir="/content/raw", local_dir=None, **kw):
    """Prepara cada dataset por separado: si uno falla, avisa y sigue con los demás.
    Si falla 'lidc' (pickle estándar), intenta 'lidc_hpu' como respaldo. Devuelve {nombre: ruta_npz}."""
    paths, errors = {}, {}
    for nm in names:
        try:
            p = PREPARERS[nm](data_dir, raw_dir=raw_dir, **kw)
            paths[nm] = p
        except Exception as e:  # noqa: BLE001
            errors[nm] = repr(e)
            print(f"⚠️ {nm}: {e}", flush=True)
            if nm == "lidc" and "lidc_hpu" not in names:
                try:
                    print("   → uso el respaldo 'lidc_hpu' (otra versión de LIDC; sus resultados van aparte).", flush=True)
                    paths["lidc_hpu"] = prepare_lidc_hpu(data_dir, raw_dir=raw_dir)
                except Exception as e2:  # noqa: BLE001
                    errors["lidc_hpu"] = repr(e2)
                    print(f"⚠️ lidc_hpu: {e2}", flush=True)
    if local_dir:  # leer del disco local de Colab es mucho más rápido que de Drive
        os.makedirs(local_dir, exist_ok=True)
        for k, p in list(paths.items()):
            dst = os.path.join(local_dir, os.path.basename(p))
            if not os.path.exists(dst) or os.path.getsize(dst) != os.path.getsize(p):
                shutil.copy(p, dst)
            paths[k] = dst
    for k, p in paths.items():
        try:
            with np.load(p) as z:
                m = json.loads(str(z["meta"]))
            print(f"✅ {k}: {m['sizes']} | {m['C']} canal(es), {m['H']}x{m['W']}, hasta {m['Amax']} anotadores")
        except Exception as e:  # noqa: BLE001
            print(f"⚠️ {k}: no pude leer {p}: {e}")
    return paths, errors


# ============================================================================ datos en GPU + aumentos
class Data:
    """Todo el dataset vive en la GPU (float16 crudo + máscaras uint8); los lotes se arman indexando."""

    def __init__(self, path, device=DEV):
        z = np.load(path)
        self.meta = json.loads(str(z["meta"]))
        m = self.meta
        self.name, self.C, self.H, self.W, self.Amax = m["name"], int(m["C"]), int(m["H"]), int(m["W"]), int(m["Amax"])
        self.aug = m.get("aug", "d4")

        def xs(s):
            x = z[f"x_{s}"]
            t = torch.from_numpy(x.astype(np.float32) / 255.0 if x.dtype == np.uint8 else x.astype(np.float32))
            return t.to(torch.float16).to(device)

        def ms(s):
            return torch.from_numpy(np.unpackbits(z[f"a_{s}"], axis=-1, count=self.W)).to(device)

        self.x = {s: xs(s) for s in ("tr", "va", "te")}
        self.a = {s: ms(s) for s in ("tr", "va", "te")}
        self.n = {s: torch.from_numpy(z[f"n_{s}"].astype(np.int64)).to(device) for s in ("tr", "va", "te")}
        self.d = {s: (torch.from_numpy(np.unpackbits(z[f"d_{s}"], axis=-1, count=self.W)).to(device)
                      if f"d_{s}" in z.files else None) for s in ("tr", "va", "te")}
        xtr = self.x["tr"].float()
        self.mu = xtr.mean((0, 2, 3), keepdim=True)
        self.sd = xtr.std((0, 2, 3), keepdim=True) + 1e-6
        del xtr
        self.N = {s: int(self.x[s].shape[0]) for s in self.x}
        self.xte = self.x["te"]

    def __repr__(self):
        return (f"Data({self.name}: {self.N['tr']}/{self.N['va']}/{self.N['te']} imágenes, {self.C} canal(es), "
                f"{self.H}x{self.W}, hasta {self.Amax} anotadores, aumentos {self.aug})")

    def norm(self, x):
        return (x.float() - self.mu) / self.sd

    def batch(self, gen, B):
        idx = torch.randint(0, self.N["tr"], (B,), generator=gen).to(self.x["tr"].device)
        x, a, n = self.x["tr"][idx].float(), self.a["tr"][idx], self.n["tr"][idx]
        x, a = augment(x, a, gen, self.aug)
        return self.norm(x), a, n

    def split(self, s):
        return self.x[s], self.a[s], self.n[s], self.d[s]


def augment(x, a, gen, spec):
    """x: [B,C,H,W] en escala cruda (0..1), a: [B,A,H,W] uint8. Transformaciones por muestra, iguales para
    la imagen y TODAS sus anotaciones."""
    B, dev = x.shape[0], x.device

    def u(lo=-1.0, hi=1.0):
        return (torch.rand(B, generator=gen) * (hi - lo) + lo).to(dev)

    if "d4" in spec:  # 8 simetrías del cuadrado (giros de 90° y espejos)
        r = torch.randint(0, 8, (B,), generator=gen).to(dev)
        xo, ao = x.clone(), a.clone()
        for k in range(1, 8):
            idx = (r == k).nonzero().flatten()
            if idx.numel() == 0:
                continue
            xs, as_ = x[idx], a[idx]
            if k & 1:
                xs, as_ = xs.flip(-1), as_.flip(-1)
            if k >> 1:
                xs, as_ = torch.rot90(xs, k >> 1, (-2, -1)), torch.rot90(as_, k >> 1, (-2, -1))
            xo[idx], ao[idx] = xs, as_
        x, a = xo, ao
    if "flip" in spec:
        for dim in (-1, -2):
            idx = (torch.rand(B, generator=gen) < 0.5).nonzero().flatten().to(dev)
            if idx.numel():
                x[idx], a[idx] = x[idx].flip(dim), a[idx].flip(dim)
    if "affine" in spec:  # rotación ±20° y escala 0.9-1.1
        ang = u() * math.radians(20)
        sc = 1 + 0.1 * u()
        cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
        zero = torch.zeros_like(cos)
        theta = torch.stack([torch.stack([cos, -sin, zero], 1), torch.stack([sin, cos, zero], 1)], 1)
        grid = F.affine_grid(theta, list(x.shape), align_corners=False)
        x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
        a = (F.grid_sample(a.float(), grid, mode="nearest", padding_mode="reflection", align_corners=False)
             > 0.5).to(a.dtype)
    if "color" in spec and x.shape[1] == 3:  # brillo, contraste y saturación ±30%
        x = x * (1 + 0.3 * u()).view(B, 1, 1, 1)
        m = x.mean((1, 2, 3), keepdim=True)
        x = (x - m) * (1 + 0.3 * u()).view(B, 1, 1, 1) + m
        g = (0.299 * x[:, :1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])
        x = ((x - g) * (1 + 0.3 * u()).view(B, 1, 1, 1) + g).clamp(0, 1)
    return x, a


# ============================================================================ bloques
def gn(c):
    for g in (8, 4, 2, 1):
        if c % g == 0:
            return nn.GroupNorm(g, c)


def up_to(x, size):
    return x if x.shape[-1] == size else F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)


def down_to(s, size):
    return s if s.shape[-1] == size else F.adaptive_avg_pool2d(s, size)


def tmap(t, ref):
    return t.view(-1, 1, 1, 1).to(ref.dtype).expand(ref.shape[0], 1, ref.shape[2], ref.shape[3])


class PreRes(nn.Module):
    """Bloque residual pre-activación: h_{k+1} = h_k + f_k(h_k)  (= paso de Euler con dt=1)."""

    def __init__(self, c):
        super().__init__()
        self.n1, self.c1 = gn(c), nn.Conv2d(c, c, 3, padding=1)
        self.n2, self.c2 = gn(c), nn.Conv2d(c, c, 3, padding=1)

    def forward(self, x):
        return x + self.c2(F.silu(self.n2(self.c1(F.silu(self.n1(x))))))


class Down(nn.Module):
    """GN + SiLU + conv con stride 2 (normalizar antes de cada transición evita desbordes en float16)."""

    def __init__(self, cin, cout):
        super().__init__()
        self.n, self.c = gn(cin), nn.Conv2d(cin, cout, 3, stride=2, padding=1)

    def forward(self, h):
        return self.c(F.silu(self.n(h)))


class Up(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.n, self.c = gn(cin), nn.Conv2d(cin, cout, 3, padding=1)

    def forward(self, h):
        return self.c(F.interpolate(F.silu(self.n(h)), scale_factor=2, mode="nearest"))


class Merge(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.n, self.c = gn(c), nn.Conv2d(2 * c, c, 1)

    def forward(self, up, skip):
        return self.c(torch.cat([up, F.silu(self.n(skip))], 1))


class UNetTrunk(nn.Module):
    """Tronco U-Net compartido por TODOS los métodos. Sitios: e0..e{L-1} (encoder; e{L-1} = cuello) y
    d{L-2}..d0 (decoder). `hook(nombre, h, feats)` permite entrenar por tramos liberando memoria."""

    def __init__(self, cin, base=32, mults=(1, 2, 4, 8), nres=1, decoder=True):
        super().__init__()
        chs = [base * m for m in mults]
        L = len(chs)
        self.chs, self.L, self.has_dec = chs, L, decoder
        self.stem = nn.Conv2d(cin, chs[0], 3, padding=1)
        self.enc = nn.ModuleList([nn.Sequential(*[PreRes(c) for _ in range(nres)]) for c in chs])
        self.down = nn.ModuleList([Down(chs[l], chs[l + 1]) for l in range(L - 1)])
        if decoder:
            self.upc = nn.ModuleList([Up(chs[l + 1], chs[l]) for l in range(L - 1)])
            self.merge = nn.ModuleList([Merge(chs[l]) for l in range(L - 1)])
            self.dec = nn.ModuleList([nn.Sequential(*[PreRes(chs[l]) for _ in range(nres)]) for l in range(L - 1)])

    def _blocks(self, seq, h, prefix, f, detach_at, local, hook):
        """Aplica los bloques de un nivel; la salida del bloque i (si no es el último) es el sitio '<nivel>.<i>'
        y la del último es el sitio '<nivel>' (p. ej. 'd1.0' y 'd1')."""
        blocks = list(seq)
        for i, blk in enumerate(blocks):
            h = blk(h)
            name = prefix if i == len(blocks) - 1 else f"{prefix}.{i}"
            f[name] = h
            if hook is not None:
                h = hook(name, h, f)
            elif local and name in detach_at:
                h = h.detach()
        return h

    def forward(self, x, detach_at=(), local=False, need_dec=True, hook=None):
        f, skips = {}, []
        h = self.stem(x)
        for l in range(self.L):
            h = self._blocks(self.enc[l], h, f"e{l}", f, detach_at, local, hook)
            skips.append(h)
            if l < self.L - 1:
                h = self.down[l](h)
        if not (need_dec and self.has_dec):
            return f, h
        for l in range(self.L - 2, -1, -1):
            h = self.upc[l](h)
            sk = skips[l].detach() if local else skips[l]
            h = self._blocks(self.dec[l], self.merge[l](h, sk), f"d{l}", f, detach_at, local, hook)
        return f, h


class ReadOut(nn.Module):
    def __init__(self, C, cout=1):
        super().__init__()
        self.n, self.c = gn(C), nn.Conv2d(C, cout, 1)

    def forward(self, h, H):
        return up_to(self.c(F.silu(self.n(h))), H)


class Head(nn.Module):
    """Cabeza del caminito: features del sitio + estado de la máscara + t -> logits de x̂1."""

    def __init__(self, cf, ch):
        super().__init__()
        self.inp = nn.Conv2d(cf + 2, ch, 3, padding=1)
        self.n1, self.c2 = gn(ch), nn.Conv2d(ch, ch, 3, padding=1)
        self.n2, self.out = gn(ch), nn.Conv2d(ch, 1, 1)

    def forward(self, f, s, t):
        s_lo = down_to(s, f.shape[-1])
        z = self.inp(torch.cat([f, s_lo.to(f.dtype), tmap(t, s_lo).to(f.dtype)], 1))
        z = self.c2(F.silu(self.n1(z)))
        return up_to(self.out(F.silu(self.n2(z))), s.shape[-1])


# ---------------------------------------------------------------- U-Net con tiempo (red de flujo de Flow-SSN)
def timestep_embedding(t, dim, max_period=10000):
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, dtype=torch.float32, device=t.device) / half)
    args = (t.float() * 1000)[:, None] * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], -1)
    return F.pad(emb, (0, 1)) if dim % 2 else emb


def gn16(c):
    return nn.GroupNorm(max(1, c // 16), c)


def zero_(m):
    for p in m.parameters():
        nn.init.zeros_(p)
    return m


class TResBlock(nn.Module):
    """Bloque residual con escala/desplazamiento por tiempo, como el de Flow-SSN (Dhariwal & Nichol simplificado)."""

    def __init__(self, cin, cout, emb, dropout=0.1, up=False, down=False):
        super().__init__()
        self.n1, self.c1 = gn16(cin), nn.Conv2d(cin, cout, 3, padding=1)
        self.up, self.down = up, down
        self.emb = nn.Linear(emb, 2 * cout)
        self.n2, self.drop = gn16(cout), nn.Dropout(dropout)
        self.c2 = zero_(nn.Conv2d(cout, cout, 3, padding=1))
        self.skip = nn.Identity() if cin == cout else nn.Conv2d(cin, cout, 3, padding=1)

    def forward(self, x, e):
        h = F.silu(self.n1(x))
        if self.up:
            h, x = F.interpolate(h, scale_factor=2, mode="nearest"), F.interpolate(x, scale_factor=2, mode="nearest")
        elif self.down:
            h, x = F.avg_pool2d(h, 2), F.avg_pool2d(x, 2)
        h = self.c1(h)
        sc, sh = self.emb(F.silu(e)).to(h.dtype).chunk(2, 1)
        h = self.n2(h) * (1 + sc[:, :, None, None]) + sh[:, :, None, None]
        return self.skip(x) + self.c2(self.drop(F.silu(h)))


class TAttn(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.n, self.qkv, self.proj = gn16(c), nn.Conv2d(c, 3 * c, 1), zero_(nn.Conv2d(c, c, 1))

    def forward(self, x):
        B, C, H, W = x.shape
        q, k, v = self.qkv(self.n(x)).reshape(B, 3, C, H * W).transpose(-1, -2).unbind(1)  # [B,N,C]
        h = F.scaled_dot_product_attention(q[:, None], k[:, None], v[:, None])[:, 0]
        return x + self.proj(h.transpose(-1, -2).reshape(B, C, H, W))


class TimeUNet(nn.Module):
    def __init__(self, cin, cout, ch=16, mults=(1, 1, 1), nres=1, dropout=0.1, attn=True):
        super().__init__()
        self.ch, emb = ch, 4 * ch
        self.temb = nn.Sequential(nn.Linear(ch, emb), nn.SiLU(), nn.Linear(emb, emb))
        c = ch * mults[0]
        self.stem = nn.Conv2d(cin, c, 3, padding=1)
        self.enc, hs = nn.ModuleList(), [c]
        for lvl, m in enumerate(mults):
            for _ in range(nres):
                self.enc.append(TResBlock(c, ch * m, emb, dropout))
                c = ch * m
                hs.append(c)
            if lvl != len(mults) - 1:
                self.enc.append(TResBlock(c, c, emb, dropout, down=True))
                hs.append(c)
        self.mid = nn.ModuleList([TResBlock(c, c, emb, dropout)] + ([TAttn(c)] if attn else [])
                                 + [TResBlock(c, c, emb, dropout)])
        self.dec = nn.ModuleList()
        for lvl, m in reversed(list(enumerate(mults))):
            for i in range(nres + 1):
                blocks = [TResBlock(c + hs.pop(), ch * m, emb, dropout)]
                c = ch * m
                if lvl and i == nres:
                    blocks.append(TResBlock(c, c, emb, dropout, up=True))
                self.dec.append(nn.ModuleList(blocks))
        self.head = nn.Sequential(gn16(c), nn.SiLU(), zero_(nn.Conv2d(c, cout, 3, padding=1)))

    def forward(self, x, t):
        e = self.temb(timestep_embedding(t, self.ch))
        h = self.stem(x)
        hs = [h]
        for b in self.enc:
            h = b(h, e)
            hs.append(h)
        for b in self.mid:
            h = b(h, e) if isinstance(b, TResBlock) else b(h)
        for blocks in self.dec:
            h = torch.cat([h, hs.pop()], 1)
            for b in blocks:
                h = b(h, e)
        return self.head(h)


# ============================================================================ modelos
class UNetDet(nn.Module):
    """U-Net determinista (BCE contra el promedio de anotadores)."""
    kind = "det"

    def __init__(self, cin, base, mults, nres):
        super().__init__()
        self.trunk, self.out = UNetTrunk(cin, base, mults, nres), ReadOut(base)

    def forward(self, img):
        return self.out(self.trunk(img)[1], img.shape[-1])


class ProbUNet(nn.Module):
    """Probabilistic U-Net (Kohl et al. 2018): prior y posterior gaussianas (z de dimensión 6) + 3 capas 1x1."""
    kind = "pun"

    def __init__(self, cin, base, mults, nres, zdim=6, beta=1.0):
        super().__init__()
        self.unet = UNetTrunk(cin, base, mults, nres)
        self.prior = UNetTrunk(cin, base, mults, nres, decoder=False)
        self.post = UNetTrunk(cin + 1, base, mults, nres, decoder=False)
        top = base * mults[-1]
        self.prior_out, self.post_out = nn.Conv2d(top, 2 * zdim, 1), nn.Conv2d(top, 2 * zdim, 1)
        self.fn = gn(base)
        self.comb = nn.Sequential(nn.Conv2d(base + zdim, base, 1), nn.ReLU(), nn.Conv2d(base, base, 1), nn.ReLU(),
                                  nn.Conv2d(base, base, 1), nn.ReLU(), nn.Conv2d(base, 1, 1))
        self.zdim, self.beta = zdim, beta

    def gauss(self, net, out, x):
        _, h = net(x, need_dec=False)
        mu, ls = out(h.mean((2, 3), keepdim=True)).flatten(1).float().chunk(2, 1)
        return mu, ls.clamp(-8.0, 4.0)

    def features(self, img):
        return F.silu(self.fn(self.unet(img)[1]))

    def logits(self, feat, z):
        zz = z.to(feat.dtype)[:, :, None, None].expand(-1, -1, feat.shape[2], feat.shape[3])
        return self.comb(torch.cat([feat, zz], 1))

    def loss(self, img, y01):
        feat = self.features(img)
        mp, lp = self.gauss(self.prior, self.prior_out, img)
        mq, lq = self.gauss(self.post, self.post_out, torch.cat([img, 2 * y01 - 1], 1))
        z = mq + lq.exp() * torch.randn_like(mq)
        lg = self.logits(feat, z).float()
        rec = F.binary_cross_entropy_with_logits(lg, y01, reduction="none").sum((1, 2, 3))
        kl = (lp - lq + (torch.exp(2 * lq) + (mq - mp) ** 2) / (2 * torch.exp(2 * lp)) - 0.5).sum(1)
        return (rec + self.beta * kl).mean() / (lg.shape[-1] * lg.shape[-2])


class SSN(nn.Module):
    """Stochastic Segmentation Network (Monteiro et al. 2020): logits ~ N(mu, P P^T + diag), rango 10, 20 muestras MC."""
    kind = "ssn"

    def __init__(self, cin, base, mults, nres, rank=10, mc=20, eps=1e-5, logd_init=None, fac_scale=1.0):
        super().__init__()
        self.trunk, self.fn = UNetTrunk(cin, base, mults, nres), gn(base)
        # 3 capas 1x1 de "recombinación" antes de las cabezas, como el SSN de LIDC (fork de PHiSeg de Monteiro)
        self.recomb = nn.Sequential(*[m for _ in range(3) for m in (nn.Conv2d(base, base, 1), gn(base), nn.ReLU())])
        self.mean, self.logd, self.fac = nn.Conv2d(base, 2, 1), nn.Conv2d(base, 2, 1), nn.Conv2d(base, 2 * rank, 1)
        self.rank, self.mc, self.eps = rank, mc, eps
        if logd_init is not None:  # arrancar casi determinista: la varianza crece solo donde hace falta
            nn.init.zeros_(self.logd.weight)
            nn.init.constant_(self.logd.bias, float(logd_init))
        if fac_scale != 1.0:
            with torch.no_grad():
                self.fac.weight.mul_(fac_scale)
                self.fac.bias.mul_(fac_scale)

    def params(self, img):
        h = self.recomb(F.silu(self.fn(self.trunk(img)[1])))
        mu = self.mean(h).float()
        d = self.logd(h).float().clamp(-12.0, 8.0).exp() + self.eps
        B, _, H, W = mu.shape
        P = self.fac(h).float().view(B, 2, self.rank, H, W).permute(0, 1, 3, 4, 2).reshape(B, 2 * H * W, self.rank)
        return mu, d, P

    def rsample(self, mu, d, P, M, gen=None, antithetic=False):
        B, K, H, W = mu.shape
        Mh = (M + 1) // 2 if antithetic else M
        er = torch.randn(Mh, B, self.rank, generator=gen, device=mu.device)
        ed = torch.randn(Mh, B, K * H * W, generator=gen, device=mu.device)
        dev = torch.einsum("bnr,mbr->mbn", P, er) + d.reshape(1, B, -1).sqrt() * ed
        if antithetic:  # muestras en pares simétricos (truco del SSN original: menos varianza en la pérdida)
            dev = torch.cat([dev, -dev])[:M]
        return (mu.reshape(1, B, -1) + dev).view(M, B, K, H, W)

    def loss(self, img, y01, warm=False):
        mu, d, P = self.params(img)
        y = y01[:, 0].long()
        if warm:  # pre-entrenamiento de la media (como el SSN original)
            return F.cross_entropy(mu, y)
        M = self.mc
        eta = self.rsample(mu, d, P, M, antithetic=True)
        logp = -F.cross_entropy(eta.flatten(0, 1), y.repeat(M, 1, 1), reduction="none").sum((1, 2)).view(M, -1)
        return -(torch.logsumexp(logp, 0) - math.log(M)).mean() / (y.shape[-1] * y.shape[-2])

    def extra_macs(self, H, W):
        return 2 * H * W * (self.rank + 1)  # P@eps + diag*eps por muestra (no son convoluciones)


class FlowSSN(nn.Module):
    """Flow-SSN continuo (De Sousa Ribeiro et al. 2025): prior N(loc(x), 1) con la U-Net y una red de flujo chica
    (16 canales, mults 1-1-1, atención en el cuello) que transporta logits -> one-hot; se resuelve con Euler."""
    kind = "fssn"

    def __init__(self, cin, base, mults, nres, ch=16, fmults=(1, 1, 1), fnres=1, attn=True, dropout=0.1,
                 base_std=1.0, T=50):
        super().__init__()
        self.trunk, self.fn, self.loc = UNetTrunk(cin, base, mults, nres), gn(base), nn.Conv2d(base, 2, 1)
        self.flow = TimeUNet(2, 2, ch, fmults, fnres, dropout, attn)
        self.base_std, self.n_steps = base_std, T

    def base(self, img):
        return self.loc(F.silu(self.fn(self.trunk(img)[1]))).float()

    def loss(self, img, y01):
        loc = self.base(img)
        u = loc + self.base_std * torch.randn_like(loc)
        y = y01[:, 0].long()
        yoh = F.one_hot(y, 2).permute(0, 3, 1, 2).float()
        t = torch.rand(img.shape[0], device=img.device)
        tt = t.view(-1, 1, 1, 1)
        return F.cross_entropy(self.flow((1 - tt) * u + tt * yoh, t).float(), y)


class FMShared(nn.Module):
    """Flow matching condicional estándar: la misma U-Net (imagen + estado + t) se itera T pasos."""
    kind = "shared"

    def __init__(self, cin, base, mults, nres, T=8):
        super().__init__()
        self.net, self.out = UNetTrunk(cin + 2, base, mults, nres), ReadOut(base)
        self.n_steps = T

    def step(self, s, t, img):
        x = torch.cat([img, s.to(img.dtype), tmap(t, s).to(img.dtype)], 1)
        return self.out(self.net(x)[1], s.shape[-1])


PLACEMENTS = ("enc", "enc_out", "dec", "dec_fine", "encdec", "late", "junction", "d0rep", "decrev")


def unet_sites(placement, L, nres=1):
    enc = [f"e{l}" for l in range(L)]
    dec = [f"d{l}" for l in range(L - 2, -1, -1)]
    if placement == "dec_fine":  # una cabeza después de CADA bloque del cuello y del decoder
        sub = lambda p: [f"{p}.{i}" for i in range(nres - 1)] + [p]  # noqa: E731
        return sub(enc[-1]) + [s for d in dec for s in sub(d)]
    if placement == "enc":
        return enc
    if placement == "enc_out":
        return enc + [dec[-1]]
    if placement == "dec":
        return [enc[-1]] + dec
    if placement == "encdec":
        return enc + dec
    if placement == "late":
        return enc[2:] + dec
    if placement == "junction":
        return [enc[-1]] + [f"j{l}" for l in range(L - 2, -1, -1)]
    if placement == "d0rep":  # control: tantas cabezas como 'dec', TODAS sobre la salida final del decoder
        return [dec[-1]] * (len(dec) + 1)
    if placement == "decrev":  # control: los mismos sitios que 'dec' en orden inverso (fino -> grueso)
        return list(reversed([enc[-1]] + dec))
    raise ValueError(f"placement desconocido: {placement} (usa uno de {PLACEMENTS})")


class UNetCaminito(nn.Module):
    """Nuestro método: una cabeza por sitio; el tiempo del flujo avanza con la profundidad de la red.
    share=True (solo con todas las cabezas en el mismo sitio): UNA cabeza compartida por todos los tramos del flujo,
    condicionada en t, como el decodificador ligero iterado de DDP. Es un control del mecanismo."""
    kind = "cam"

    def __init__(self, cin, base, mults, nres, Ch=32, placement="dec", local=False, share=False):
        super().__init__()
        L = len(mults)
        self.sites = unet_sites(placement, L, nres)
        if local and len(set(self.sites)) < len(self.sites):
            raise ValueError("el entrenamiento local necesita un sitio distinto para cada cabeza")
        if share and len(set(self.sites)) != 1:
            raise ValueError("share=True necesita que todas las cabezas estén en el mismo sitio (placement='d0rep')")
        self.need_dec = any(n[0] in "dj" for n in self.sites)
        self.trunk = UNetTrunk(cin, base, mults, nres, decoder=self.need_dec)
        chs = self.trunk.chs

        def cf(n):
            lvl = int(n[1:].split(".")[0])
            return 2 * chs[lvl] if n[0] == "j" else chs[lvl]

        if share:  # el mismo módulo en todas las posiciones: parámetros compartidos (se cuentan una vez)
            h = Head(cf(self.sites[0]), Ch)
            self.heads = nn.ModuleList([h] * len(self.sites))
        else:
            self.heads = nn.ModuleList([Head(cf(n), Ch) for n in self.sites])
        self.n_steps, self.local, self.share = len(self.sites), local, bool(share)
        self.detach_at = {("d" + n[1:]) if n[0] == "j" else n for n in self.sites}

    def site_feat(self, n, f):
        if n[0] == "j":
            e = f["e" + n[1:]]
            return torch.cat([e.detach() if self.local else e, f["d" + n[1:]]], 1)
        return f[n]

    def features(self, img):
        f, _ = self.trunk(img, self.detach_at, self.local, self.need_dec)
        return [self.site_feat(n, f) for n in self.sites]

    def head(self, j, feats, s, t):
        return self.heads[j](feats[j], s, t)


def build_model(cfg, cin):
    m, b, mu, nr = cfg["model"], int(cfg["base"]), tuple(cfg["mults"]), int(cfg["nres"])
    if m == "unet":
        return UNetDet(cin, b, mu, nr)
    if m == "prob_unet":
        return ProbUNet(cin, b, mu, nr, int(cfg["zdim"]), float(cfg["beta"]))
    if m == "ssn":
        return SSN(cin, b, mu, nr, int(cfg["ssn_rank"]), int(cfg["ssn_mc"]), logd_init=cfg.get("ssn_logd_init"),
                   fac_scale=float(cfg.get("ssn_fac_scale", 1.0)))
    if m == "flowssn":
        return FlowSSN(cin, b, mu, nr, int(cfg["flow_ch"]), tuple(cfg["flow_mults"]), int(cfg["flow_nres"]),
                       bool(cfg["flow_attn"]), float(cfg["flow_dropout"]), float(cfg["base_std"]), int(cfg["flow_T"]))
    if m == "fm":
        return FMShared(cin, b, mu, nr, int(cfg["T"]))
    if m == "cam":
        return UNetCaminito(cin, b, mu, nr, int(cfg["Ch"]), cfg["placement"], bool(cfg["local"]),
                            bool(cfg.get("share", False)))
    raise ValueError(f"modelo desconocido: {m}")


# ============================================================================ configuración
DEFAULTS = dict(
    base=32, mults=(1, 2, 4, 8), nres=2,                      # tronco U-Net compartido por todos
    Ch=32, placement="dec", local=False,                       # caminito
    T=8,                                                       # FM estándar (pasos de inferencia principales)
    zdim=6, beta=1.0,                                          # Prob. U-Net
    ssn_rank=10, ssn_mc=20, ssn_warm=0.1,                      # SSN (fracción inicial entrenando solo la media)
    ssn_logd_init=-4.0, ssn_fac_scale=0.1,                     # SSN arranca casi determinista (más estable)
    flow_ch=16, flow_mults=(1, 1, 1), flow_nres=1, flow_attn=True, flow_dropout=0.1, base_std=1.0, flow_T=50,
    val_T_fssn=8,                                              # Flow-SSN valida con 8 pasos (como el artículo)
    bs=32, lr=5e-4, wd=1e-4, warmup=1000, ema=0.999, clip=1.0, seed=0, iters=30000,
    val_every=3000, val_images=512, val_S=16,
    eval_S=(16, 100), eval_bs=16, max_test=None,
    ckpt_every=5000, ckpt_minutes=5.0, log_every=500, keep_ckpt=False,
)
DATASET_DEFAULTS = {
    "lidc": dict(iters=40000, val_every=4000),
    "lidc_hpu": dict(iters=40000, val_every=4000),
    "refuge": dict(iters=15000, val_every=1500),
    "ima": dict(iters=20000, val_every=2000),
    "synth": dict(iters=4000, val_every=1000, lr=1e-3, nres=1),
}
METHODS = {
    # --- núcleo (lo que va en la tabla principal del paper)
    "cam_dec": dict(model="cam", placement="dec"),
    "fm": dict(model="fm"),
    "flowssn": dict(model="flowssn"),
    "ssn": dict(model="ssn"),
    "prob_unet": dict(model="prob_unet"),
    "unet": dict(model="unet"),
    "cam_dec_local": dict(model="cam", placement="dec", local=True),
    # --- ablaciones del caminito
    "cam_late": dict(model="cam", placement="late"),
    "cam_junction": dict(model="cam", placement="junction"),
    "cam_encdec": dict(model="cam", placement="encdec"),
    "cam_enc": dict(model="cam", placement="enc"),
    "cam_dec_ch16": dict(model="cam", placement="dec", Ch=16),
    "cam_dec_ch64": dict(model="cam", placement="dec", Ch=64),
    "cam_dec_fine": dict(model="cam", placement="dec_fine"),
    # --- controles del mecanismo (v2.4): ¿importa que cada tramo del flujo lea una profundidad distinta?
    "cam_d0_shared": dict(model="cam", placement="d0rep", share=True),  # UNA cabeza sobre d0, iterada (tipo DDP)
    "cam_d0x4": dict(model="cam", placement="d0rep"),                    # una cabeza por tramo, todas sobre d0
    "cam_dec_rev": dict(model="cam", placement="decrev"),                # los sitios del decoder en orden inverso
    # --- control de convergencia (v2.4, opcional): el doble de iteraciones para los 3 mejores
    "cam_dec_2x": dict(model="cam", placement="dec", iters_mult=2),
    "flowssn_2x": dict(model="flowssn", iters_mult=2),
    "fm_2x": dict(model="fm", iters_mult=2),
}
CORE = ["cam_dec", "fm", "flowssn", "ssn", "prob_unet", "unet", "cam_dec_local"]
ABLATIONS = ["cam_dec_fine", "cam_late", "cam_junction", "cam_encdec", "cam_enc", "cam_dec_ch16", "cam_dec_ch64"]
MECH_METHODS = ["cam_d0_shared", "cam_d0x4", "cam_dec_rev"]
BUDGET_PAIRS = [("cam_dec", "cam_dec_2x"), ("flowssn", "flowssn_2x"), ("fm", "fm_2x")]  # (presupuesto normal, doble)
BUDGET_METHODS = [b for _, b in BUDGET_PAIRS]
REF_METHOD = "cam_dec"  # (= REF, el método principal del análisis)
CAM_KS = (1, 2, 4, 8)  # subpasos por cabeza que se evalúan (mismo entrenamiento); k se elige con la validación
PRESET_NAMES = ("paper", "piloto", "prueba")


def preset_overrides(preset, dataset):
    d = dict(DEFAULTS)
    d.update(DATASET_DEFAULTS.get(dataset, {}))
    if preset == "paper":
        return {}
    if preset == "piloto":  # un tercio de las iteraciones: para ver la tendencia antes de gastar el presupuesto
        return dict(iters=max(1, d["iters"] // 3), val_every=max(1, d["val_every"] // 3), warmup=300)
    if preset == "prueba":  # solo verifica que todo corra de punta a punta
        return dict(iters=30, val_every=15, val_images=16, eval_S=(4, 8), max_test=24, log_every=10, warmup=5,
                    ckpt_every=15, eval_bs=8, ssn_mc=4)
    raise ValueError(f"preset desconocido: {preset} (usa uno de {PRESET_NAMES})")


def make_cfg(method, dataset, seed=0, preset="paper", extra=None):
    if method not in METHODS:
        raise ValueError(f"método desconocido: {method}")
    cfg = dict(DEFAULTS)
    cfg.update(DATASET_DEFAULTS.get(dataset, {}))
    cfg.update(preset_overrides(preset, dataset))
    cfg.update(METHODS[method])
    cfg.update(extra or {})
    mult = cfg.pop("iters_mult", None)
    if mult:  # control de convergencia: mismo protocolo con más iteraciones (y el mismo número de validaciones)
        cfg["iters"] = int(int(cfg["iters"]) * float(mult))
        cfg["val_every"] = int(int(cfg["val_every"]) * float(mult))
    cfg.update(method=method, dataset=dataset, seed=int(seed), preset=preset, name=f"{method}_s{int(seed)}")
    for k in ("mults", "flow_mults", "eval_S"):
        cfg[k] = [int(v) for v in cfg[k]]
    return cfg


def eval_variants(cfg):
    """Variantes de inferencia que se evalúan con UN mismo entrenamiento (barridos de costo)."""
    full = tuple(cfg["eval_S"])
    light = (min(full),)
    m = cfg["model"]
    if m == "fm":
        return [dict(tag="", T=int(cfg["T"]), S=full)] + [dict(tag=f"_T{T}", T=T, S=light)
                                                        for T in (1, 2, 4, 16) if T != int(cfg["T"])]
    if m == "flowssn":
        v = [dict(tag="", T=int(cfg["flow_T"]), S=full)]
        return v + ([dict(tag="_T10", T=10, S=full)] if int(cfg["flow_T"]) != 10 else [])
    if m == "cam":  # subpasos por cabeza: son baratos, así que se evalúan completos (k se elige en validación)
        return [dict(tag="" if k == 1 else f"_k{k}", k=k, S=full) for k in CAM_KS]
    return [dict(tag="", S=full)]


T_DEFAULT = {"fm": "T", "flowssn": "flow_T"}  # (v2.5) campo de cfg con el T principal de cada método iterado


def val_T_cands(cfg):
    """(v2.5) Pasos T de inferencia entre los que se elige con validación: los mismos que se evalúan en la prueba
    (FM: 1, 2, 4, 8 y 16; Flow-SSN: 10 y 50). Vacío para los demás métodos."""
    if cfg.get("model") not in T_DEFAULT:
        return ()
    return tuple(sorted({int(v["T"]) for v in eval_variants(cfg) if v.get("T")}))


def _val_T_path(rdir):
    return os.path.join(rdir, "val_T.json")


def _read_val_T(rdir):
    try:
        with open(_val_T_path(rdir)) as f:
            v = json.load(f)
        return {str(k): float(x) for k, x in v.items() if isinstance(x, (int, float)) and math.isfinite(x)}
    except Exception:  # noqa: BLE001
        return {}


def _val_T_missing(rdir, cfg):
    """T de val_T_cands(cfg) que todavía no tienen GED de validación guardado en val_T.json."""
    have = _read_val_T(rdir)
    return [T for T in val_T_cands(cfg) if str(T) not in have]


def default_queue(datasets=("lidc", "refuge", "ima"), seeds=(0, 1, 2), methods=None, ablations=True,
                  ablation_seeds=(0,), ablation_datasets=("lidc",)):
    """Orden: semilla por semilla (así cada semilla completa ya sirve), dataset por dataset, método por método."""
    methods = list(methods or CORE)
    q = []
    for s in seeds:
        for ds in datasets:
            q += [(ds, m, s) for m in methods]
    if ablations:
        for s in ablation_seeds:
            for ds in ablation_datasets:
                if ds in datasets:
                    q += [(ds, m, s) for m in ABLATIONS]
    return q


def missing_queue(seeds=(0, 1, 2), mech=True, mech_datasets=("lidc", "refuge"), ch16=True, ch16_datasets=("lidc",),
                  k8=True, k8_datasets=("lidc", "lidc_hpu", "refuge", "ima"), k8_methods=("cam_dec",),
                  budget=False, budget_datasets=("lidc",), budget_seeds=(0,), ddp=False,
                  ddp_datasets=("lidc_hpu", "ima"), val_T=False, val_T_datasets=("lidc", "lidc_hpu", "refuge", "ima")):
    """Cola de la v2.4 (y v2.5): lo que faltaba para el paper.
    - mech: controles del mecanismo (una cabeza compartida en d0, 4 cabezas en d0, orden invertido), 3 semillas.
    - ch16: cabezas de 16 canales con 3 semillas (en v2.3 solo había 1 semilla, en lidc_hpu).
    - k8: las corridas YA hechas del caminito solo se re-evalúan con k=8 (sin reentrenar: usan su best.pt).
    - ddp (v2.5): la cabeza compartida sobre d0 (tipo DDP) en más datasets, 3 semillas.
    - val_T (v2.5): las corridas YA hechas de FM y Flow-SSN solo calculan el GED de validación con cada T (sin
      reentrenar), para elegir T con la misma regla que la k del caminito.
    El caminito (cam_dec) de cada dataset con controles también entra: si ya está hecho se salta; si no existe (otra
    carpeta), se entrena, porque los controles se comparan contra él. Lo de val_T va primero: es barato (no entrena)."""
    q = []
    if val_T:
        q += [(ds, m, s) for s in seeds for ds in val_T_datasets for m in ("fm", "flowssn")]
    for s in seeds:
        if mech:
            q += [(ds, m, s) for ds in mech_datasets for m in MECH_METHODS]
        if ddp:
            q += [(ds, "cam_d0_shared", s) for ds in ddp_datasets]
        if k8:
            q += [(ds, m, s) for ds in k8_datasets for m in k8_methods]
        if mech:
            q += [(ds, REF_METHOD, s) for ds in mech_datasets]
        if ddp:
            q += [(ds, REF_METHOD, s) for ds in ddp_datasets]
        if ch16:
            q += [(ds, "cam_dec_ch16", s) for ds in ch16_datasets] + [(ds, REF_METHOD, s) for ds in ch16_datasets]
    if budget:  # opcional: el doble de iteraciones para el caminito, Flow-SSN y FM (al final de la cola)
        q += [(ds, m, s) for s in budget_seeds for ds in budget_datasets for m in BUDGET_METHODS]
        q += [(ds, a, s) for s in budget_seeds for ds in budget_datasets for a, _ in BUDGET_PAIRS]
    seen, out = set(), []
    for x in q:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def archive_runs(root, items, motivo, log=print):
    """Aparta corridas terminadas a <root>/archivo/<dataset>/<método>_s<semilla> para que la cola las vuelva a
    entrenar desde cero (p. ej. una que empezó en otra GPU). Cada corrida se archiva UNA sola vez: si ya hay una copia
    en archivo/, no se toca la nueva. Nada se borra. Devuelve las que movió."""
    moved = []
    for ds, m, s in items:
        src = os.path.join(root, "runs", ds, f"{m}_s{s}")
        dst = os.path.join(root, "archivo", ds, f"{m}_s{s}")
        if os.path.exists(dst):
            log(f"   {ds}/{m}_s{s}: la original ya se archivó antes (está en archivo/).")
            continue
        if not os.path.isdir(src):
            log(f"   {ds}/{m}_s{s}: no existe; no hay nada que archivar.")
            continue
        if os.path.exists(os.path.join(src, "lock.json")):
            log(f"   {ds}/{m}_s{s}: otra sesión la está usando (lock.json); no la muevo.")
            continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.move(src, dst)
        with open(os.path.join(dst, "MOTIVO.txt"), "w") as f:
            f.write(f"Archivada el {time.strftime('%Y-%m-%d %H:%M:%S')} por flowseg {__version__}: {motivo}\n")
        moved.append((ds, m, s))
        log(f"   {ds}/{m}_s{s}: archivada en archivo/; la cola la vuelve a entrenar desde cero.")
    return moved


def set_aside_partial(root, items, gpu=None, log=print, wait_s=None, poll_s=15.0):
    """v2.4.4: para corridas cuya original ya se archivó (archive_runs), aparta todo reentrenamiento que no consta que
    se hizo en esta GPU: a medias (p. ej. la v2.4.3 corrida por error en una T4) o incluso terminado. Va a
    <root>/archivo/<dataset>/<método>_s<semilla>_parcial<n> (o _otra_gpu<n> si estaba terminado) y la cola la entrena
    desde cero aquí; así nunca se reanuda ni se usa una corrida de otra GPU. Solo se queda la que tiene train_gpu.json
    con esta misma GPU (la v2.4.4 lo escribe al empezar a entrenar). Si otra sesión viva la tiene, espera a que su
    candado caduque (≈5 min después de que esa sesión se cortó). Nada se borra.
    Devuelve (apartadas, en_uso); las que siguen en uso por otra sesión no deben correr en esta."""
    gpu = gpu or gpu_name()
    wait_s = LOCK_STALE_S + 60 if wait_s is None else wait_s
    moved, busy = [], []
    for ds, m, s in items:
        name = f"{m}_s{s}"
        src = os.path.join(root, "runs", ds, name)
        if not os.path.isdir(os.path.join(root, "archivo", ds, name)):
            log(f"   {ds}/{name}: la original todavía no está en archivo/; no se toca nada.")
            continue
        if not os.path.isdir(src):
            log(f"   {ds}/{name}: se entrena desde cero en esta GPU ({gpu}).")
            continue
        try:
            with open(os.path.join(src, "train_gpu.json")) as f:
                started = json.load(f).get("gpu")
        except Exception:  # noqa: BLE001 — sin registro (la v2.4.3 y anteriores no lo anotaban)
            started = None
        done = os.path.exists(os.path.join(src, "train_done.json")) and os.path.exists(os.path.join(src, "best.pt"))
        if started == gpu:
            log(f"   {ds}/{name}: " + ("ya se entrenó completa en esta GPU." if done else
                                       f"el entrenamiento a medias empezó en esta GPU ({gpu}); se reanuda."))
            continue
        t0 = time.time()
        if locked_by_other(src):
            log(f"   {ds}/{name}: la tiene otra sesión (último latido hace {lock_owner(src)[1]:.0f} s). Si es una que "
                f"desconectaste, su candado caduca solo a los {LOCK_STALE_S // 60} min; espero...")
            while locked_by_other(src) and time.time() - t0 < wait_s:
                time.sleep(poll_s)
        if locked_by_other(src):
            log(f"   ⚠️ {ds}/{name}: otra sesión la sigue usando. Ciérrala (Runtime → Manage sessions → Terminate) y "
                "vuelve a correr todo; mientras, esta sesión no la toca.")
            busy.append((ds, m, s))
            continue
        done = os.path.exists(os.path.join(src, "train_done.json")) and os.path.exists(os.path.join(src, "best.pt"))
        if done:
            hasta = "terminado"
        else:
            try:
                with open(os.path.join(src, "progress.json")) as f:
                    pj = json.load(f)
                hasta = f"a medias, iteración {int(pj['it'])} de {int(pj['iters'])}"
            except Exception:  # noqa: BLE001 — se cortó antes del primer checkpoint
                hasta = "a medias, sin checkpoint todavía"
        suf = "otra_gpu" if done else "parcial"
        n = 1
        while os.path.exists(os.path.join(root, "archivo", ds, f"{name}_{suf}{n}")):
            n += 1
        dst = os.path.join(root, "archivo", ds, f"{name}_{suf}{n}")
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        try:  # el candado viejo no viaja al archivo
            os.remove(os.path.join(src, "lock.json"))
        except OSError:
            pass
        shutil.move(src, dst)
        donde = f"empezó en {started}" if started else "no tiene registro de la GPU en que empezó (la v2.4.3 no lo anotaba)"
        with open(os.path.join(dst, "MOTIVO.txt"), "w") as f:
            f.write(f"Apartada el {time.strftime('%Y-%m-%d %H:%M:%S')} por flowseg {__version__}: reentrenamiento "
                    f"({hasta}) que {donde}; se entrena desde cero en {gpu}.\n")
        moved.append((ds, m, s))
        log(f"   {ds}/{name}: había un reentrenamiento ({hasta}) que {donde}. Lo aparté en "
            f"archivo/{ds}/{name}_{suf}{n}; se entrena desde cero en esta GPU ({gpu}).")
    return moved, busy


# ============================================================================ entrenamiento
def pick_rater(A, nr, gen):
    """Un anotador válido al azar por imagen (las imágenes pueden tener distinto número de anotadores)."""
    B = A.shape[0]
    u = torch.rand(B, generator=gen).to(A.device)
    ai = torch.minimum((u * nr.float()).long(), nr - 1)
    return A[torch.arange(B, device=A.device), ai].unsqueeze(1).float()


def soft_label(A, nr):
    valid = (torch.arange(A.shape[1], device=A.device)[None] < nr[:, None]).float()
    return (A.float() * valid[:, :, None, None]).sum(1, keepdim=True) / nr.view(-1, 1, 1, 1).float()


def loss_fn(model, cfg, img, A, nr, gen, it=0):
    k = model.kind
    with amp():
        if k == "det":
            return F.binary_cross_entropy_with_logits(model(img).float(), soft_label(A, nr))
        y01 = pick_rater(A, nr, gen)
        if k == "pun":
            return model.loss(img, y01)
        if k == "ssn":
            return model.loss(img, y01, warm=it < float(cfg["ssn_warm"]) * int(cfg["iters"]))
        if k == "fssn":
            return model.loss(img, y01)
        y = 2 * y01 - 1
        B = img.shape[0]
        if k == "shared":
            t = torch.rand(B, device=img.device)
            z0 = torch.randn_like(y)
            tt = t.view(-1, 1, 1, 1)
            return F.binary_cross_entropy_with_logits(model.step((1 - tt) * z0 + tt * y, t, img).float(), y01)
        feats = model.features(img)  # caminito (global): la cabeza j cubre el intervalo [j/n, (j+1)/n)
        n, losses = model.n_steps, []
        for j in range(n):
            t = (j + torch.rand(B, device=img.device)) / n
            z0 = torch.randn_like(y)
            tt = t.view(-1, 1, 1, 1)
            out = model.head(j, feats, (1 - tt) * z0 + tt * y, t)
            losses.append(F.binary_cross_entropy_with_logits(out.float(), y01))
        return torch.stack(losses).mean()


def cam_local_backward(model, cfg, img, A, nr, gen, backward):
    """Caminito con entrenamiento local POR TRAMOS: cada cabeza hace backward apenas se calcula su sitio y el
    grafo de ese tramo se libera. Mismos gradientes que la versión con detach, con menos memoria pico."""
    y01 = pick_rater(A, nr, gen)
    y = 2 * y01 - 1
    B, n = img.shape[0], model.n_steps
    idx = {s: j for j, s in enumerate(model.sites)}
    losses = []

    def hook(name, h, f):
        site = name if name in idx else ("j" + name[1:] if name[0] == "d" and ("j" + name[1:]) in idx else None)
        if site is None:
            return h
        j = idx[site]
        t = (j + torch.rand(B, device=img.device)) / n
        z0 = torch.randn_like(y)
        tt = t.view(-1, 1, 1, 1)
        out = model.heads[j](model.site_feat(site, f), (1 - tt) * z0 + tt * y, t)
        lj = F.binary_cross_entropy_with_logits(out.float(), y01)
        with no_amp():
            backward(lj / n)
        losses.append(lj.detach())
        return h.detach()

    with amp():
        model.trunk(img, model.detach_at, True, model.need_dec, hook=hook)
    return torch.stack(losses).mean()


class EMA:
    def __init__(self, model, decay):
        self.decay = float(decay)
        self.model = copy.deepcopy(model).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model, it):
        d = min(self.decay, (1.0 + it) / (10.0 + it))
        pe, p = list(self.model.parameters()), [q.detach() for q in model.parameters()]
        try:
            torch._foreach_lerp_(pe, p, 1.0 - d)
        except (AttributeError, RuntimeError):
            for a, b in zip(pe, p):
                a.lerp_(b, 1.0 - d)
        for be, b in zip(self.model.buffers(), model.buffers()):
            be.copy_(b)


def _save_atomic(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


NAN_PATIENCE = 20   # pasos seguidos con pérdida no finita antes de intervenir
SNAP_EVERY = 250    # cada cuántas iteraciones se guarda en memoria un estado sano
_CRASH_AT = int(os.environ.get("FLOWSEG_TEST_CRASH_AT", "0"))  # solo para pruebas: simula una desconexión


def _state(model, opt, sched, scaler, gen, it):
    return dict(model={k: v.detach().clone() for k, v in model.state_dict().items()},
                opt=copy.deepcopy(opt.state_dict()), sched=copy.deepcopy(sched.state_dict()),
                scaler=copy.deepcopy(scaler.state_dict()) if scaler is not None else None,
                gen=gen.get_state(), rng_cpu=torch.get_rng_state(),
                rng_cuda=torch.cuda.get_rng_state() if DEV.type == "cuda" else None, it=int(it))


def _restore(st, model, opt, sched, scaler, gen):
    model.load_state_dict(st["model"])
    opt.load_state_dict(st["opt"])
    sched.load_state_dict(st["sched"])
    if scaler is not None and st.get("scaler"):
        scaler.load_state_dict(st["scaler"])
    gen.set_state(st["gen"])
    torch.set_rng_state(st["rng_cpu"])
    if DEV.type == "cuda" and st.get("rng_cuda") is not None:
        torch.cuda.set_rng_state(st["rng_cuda"])
    return int(st["it"])


def _grad_step(model, cfg, img, A, nr, gen, it, micro, scaler):
    """Calcula los gradientes del lote completo, partido en `micro` partes si hace falta memoria (acumulación de
    gradientes con pesos tamaño/lote: equivale a la media del lote completo; GroupNorm no depende del lote).
    Devuelve el valor de la pérdida (nan si no es finita; en ese caso no se debe dar el paso)."""
    B = img.shape[0]
    parts = max(1, min(int(micro), B))
    sizes = [B // parts + (1 if i < B % parts else 0) for i in range(parts)]
    tot, i0 = 0.0, 0
    for sz in sizes:
        sl, w = slice(i0, i0 + sz), sz / B
        i0 += sz

        def bw(l, w=w):
            (scaler.scale(l * w) if scaler is not None else l * w).backward()

        if model.kind == "cam" and model.local:
            loss = cam_local_backward(model, cfg, img[sl], A[sl], nr[sl], gen, bw)
            lv = float(loss.detach())
        else:
            loss = loss_fn(model, cfg, img[sl], A[sl], nr[sl], gen, it)
            lv = float(loss.detach())
            if math.isfinite(lv):
                bw(loss)
        if not math.isfinite(lv):
            return float("nan")
        tot += w * lv
    return tot


def _make_sched(opt, warm, iters):
    def f(i):
        return min(1.0, (i + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(i, iters) / iters))
    return torch.optim.lr_scheduler.LambdaLR(opt, f)


def _make_scaler():
    if DEV.type != "cuda":
        return None
    try:
        return torch.amp.GradScaler("cuda", enabled=USE_SCALER)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=USE_SCALER)


def _opt_step(model, opt, scaler, use_sc, clip):
    """Recorte de gradiente + paso del optimizador (con GradScaler en float16: salta pasos con inf/NaN)."""
    if use_sc:
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        scaler.step(opt)
        scaler.update()
    else:
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        if torch.isfinite(gnorm):
            opt.step()


@torch.no_grad()
def validate(model, cfg, data, k=1, T=None):
    """GED de validación (val_S muestras sobre las primeras val_images imágenes). T: pasos de inferencia de FM o
    Flow-SSN (por omisión, los del entrenamiento: T de FM y val_T_fssn de Flow-SSN)."""
    S = int(cfg["val_S"])
    if T is None:
        T = int(cfg["val_T_fssn"]) if model.kind == "fssn" else None
    res, _, _ = evaluate(model, cfg, data, "va", (S,), T=T, k=k, max_images=int(cfg["val_images"]), light=True,
                         want_traj=False, n_examples=0)
    return float(res[f"ged{S}"])


def train(model, cfg, data, rdir, log):
    """Entrena con AdamW + coseno + EMA; valida el EMA cada val_every iteraciones y guarda el mejor (menor GED de
    validación) en best.pt. Reanudable desde ckpt.pt. Devuelve el estado (tiempos, memoria, historia)."""
    ck_path, best_path = os.path.join(rdir, "ckpt.pt"), os.path.join(rdir, "best.pt")
    iters = int(cfg["iters"])
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["wd"]))
    sched = _make_sched(opt, max(1, min(int(cfg["warmup"]), iters // 10)), iters)
    scaler = _make_scaler()
    gen = torch.Generator().manual_seed(int(cfg["seed"]) + 12345)
    ema = EMA(model, cfg["ema"])
    st = dict(it=0, train_s=0.0, val_s=0.0, best=None, best_it=None, hist=[], mem=None, fp32=False, rescues=0,
              micro=1, micro_it=0)
    if os.path.exists(ck_path):
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        _restore(ck, model, opt, sched, scaler, gen)
        ema.model.load_state_dict(ck["ema"])
        st.update(ck["st"])
        _FORCE_FP32[0] = bool(st["fp32"])
        if st["it"] < iters:
            log(f"reanudando desde la iteración {st['it']}/{iters}" + (" (en float32)" if st["fp32"] else ""))
        if int(st.get("micro", 1)) > 1:  # quizá ahora hay más memoria (otra GPU): se prueba otra vez el lote entero
            st["micro"], st["micro_it"] = 1, st["it"]
    else:  # empieza desde cero: se anota en qué GPU, para no reanudarlo después en otra (v2.4.4, set_aside_partial)
        _atomic_json(dict(gpu=gpu_name(), amp=amp_name(), version=__version__, time=time.strftime("%Y-%m-%d %H:%M:%S")),
                     os.path.join(rdir, "train_gpu.json"))

    def save_best():
        _save_atomic({"model": ema.model.state_dict(), "it": st["it"], "val_ged": st["best"]}, best_path)

    if st["it"] >= iters:
        if not os.path.exists(best_path):
            save_best()
        return st

    def save_ckpt():
        ck = _state(model, opt, sched, scaler, gen, st["it"])
        ck.update(ema=ema.model.state_dict(), st=copy.deepcopy(st))
        _save_atomic(ck, ck_path)
        _atomic_json(dict(it=st["it"], iters=iters, best=st["best"], fp32=st["fp32"],
                          time=time.strftime("%Y-%m-%d %H:%M:%S")), os.path.join(rdir, "progress.json"))

    val_every, log_every, ck_every = int(cfg["val_every"]), int(cfg["log_every"]), int(cfg["ckpt_every"])
    model.train()
    snap = _state(model, opt, sched, scaler, gen, st["it"])
    bad, run_loss, n_loss, it0 = 0, 0.0, 0, st["it"]
    t_seg = t_ck = time.time()
    sess_train = 0.0
    mem_pending = st["mem"] is None and DEV.type == "cuda"
    report(force=True, phase="train", it=st["it"], iters=iters)
    in_val = False
    try:
        while st["it"] < iters:
            it = st["it"]
            if _CRASH_AT and it == _CRASH_AT and it > it0:
                os._exit(3)
            if _STOP[0]:
                raise Interrupted()
            if st["micro"] > 1 and it - int(st.get("micro_it", 0)) >= 2000:
                st["micro"], st["micro_it"] = st["micro"] // 2, it  # ¿ya se liberó memoria? (otros procesos)
                log(f"pruebo de nuevo con el lote dividido en {st['micro']} parte(s)")
            report(phase="train", it=it, iters=iters, micro=st["micro"])
            measure = mem_pending and it == it0 + 2  # 3a iteración: el optimizador ya creó su estado
            if measure:
                sync()
                torch.cuda.reset_peak_memory_stats()
                base_mem = torch.cuda.memory_allocated()
            img, A, nr = data.batch(gen, int(cfg["bs"]))
            opt.zero_grad(set_to_none=True)
            use_sc = scaler is not None and scaler.is_enabled() and not _FORCE_FP32[0]
            try:
                lv = _grad_step(model, cfg, img, A, nr, gen, it, st["micro"], scaler if use_sc else None)
            except torch.cuda.OutOfMemoryError:
                # No cabe el lote completo en esta GPU: se parte en más pedazos (mismo lote efectivo) y se repite el paso.
                opt.zero_grad(set_to_none=True)
                img = A = nr = None
                torch.cuda.empty_cache()
                if st["micro"] >= int(cfg["bs"]):
                    raise
                st["micro"], st["micro_it"] = st["micro"] * 2, it
                log(f"memoria de la GPU insuficiente: cada lote se divide en {st['micro']} partes "
                    f"(el lote efectivo sigue siendo {cfg['bs']}; el resultado es equivalente)")
                continue
            if math.isfinite(lv):
                _opt_step(model, opt, scaler, use_sc, float(cfg["clip"]))
                bad = 0
            else:
                opt.zero_grad(set_to_none=True)  # no se toca ningún peso con una pérdida no finita
                bad += 1
            sched.step()
            st["it"] += 1
            if measure:
                sync()
                peak = torch.cuda.max_memory_allocated()
                st["mem"] = dict(peak_mb=peak / 2 ** 20, act_mb=(peak - base_mem) / 2 ** 20, bs=int(cfg["bs"]),
                                 micro=int(st["micro"]), gpu=torch.cuda.get_device_name())
                mem_pending = False
            if bad >= NAN_PATIENCE:
                st["rescues"] += 1
                if st["rescues"] > 4:
                    raise FloatingPointError("la pérdida sigue sin ser finita incluso en float32 con LR reducido")
                st["it"] = _restore(snap, model, opt, sched, scaler, gen)
                if not _FORCE_FP32[0]:
                    _FORCE_FP32[0] = st["fp32"] = True
                    log(f"inestabilidad numérica: vuelvo al estado sano de la iteración {st['it']} y sigo en float32")
                else:
                    sched.base_lrs = [b * 0.5 for b in sched.base_lrs]
                    log(f"inestabilidad numérica: vuelvo a la iteración {st['it']} y bajo el LR a la mitad")
                bad, run_loss, n_loss = 0, 0.0, 0
                model.train()
                continue
            if bad == 0:
                ema.update(model, st["it"])
                run_loss, n_loss = run_loss + lv, n_loss + 1
                if st["it"] % SNAP_EVERY == 0:
                    snap = _state(model, opt, sched, scaler, gen, st["it"])
            done = st["it"]
            if done % log_every == 0 or done == iters:
                el = sess_train + (time.time() - t_seg)
                rate = (done - it0) / max(el, 1e-6)
                loss_txt = f"{run_loss / n_loss:.4f}" if n_loss else "no finita"
                log(f"it {done}/{iters}  pérdida {loss_txt}  {rate:.1f} it/s  faltan ~{(iters - done) / max(rate, 1e-6) / 60:.1f} min")
                run_loss, n_loss = 0.0, 0
            if val_every and bad == 0 and (done % val_every == 0 or done == iters):
                dt = time.time() - t_seg
                st["train_s"] += dt
                sess_train += dt
                t0 = time.time()
                in_val = True
                report(force=True, phase="val", it=done, iters=iters)
                try:
                    g = validate(ema.model, cfg, data)
                except FloatingPointError:
                    g = float("nan")
                st["val_s"] += time.time() - t0
                if DEV.type == "cuda":
                    torch.cuda.empty_cache()  # suelta lo que reservó la validación (evita fragmentar la memoria)
                st["hist"].append([done, g])
                if math.isfinite(g) and (st["best"] is None or g < st["best"]):
                    st["best"], st["best_it"] = g, done
                    save_best()
                best_txt = f"{st['best']:.4f} (it {st['best_it']})" if st["best"] is not None else "—"
                log(f"   validación (EMA): GED({cfg['val_S']}) {g:.4f} | mejor {best_txt}")
                model.train()
                t_seg = time.time()
                in_val = False
                report(force=True, phase="train", it=done, iters=iters)
            if bad == 0 and (done % ck_every == 0 or time.time() - t_ck > 60 * float(cfg["ckpt_minutes"]) or done == iters):
                dt = time.time() - t_seg
                st["train_s"] += dt
                sess_train += dt
                save_ckpt()
                t_seg = t_ck = time.time()
    except Interrupted:
        # Detener a pedido (SIGTERM): checkpoint con el último paso completo y salida limpia. Si se cortó a mitad de
        # una validación no se guarda (al reanudar se repiten esos pasos y la validación no se pierde).
        if not in_val and bad == 0:
            st["train_s"] += time.time() - t_seg
            save_ckpt()
            log(f"detenido en la iteración {st['it']}/{iters}; se reanuda desde aquí")
        else:
            log("detenido; se reanuda desde el último checkpoint")
        raise
    if st["best"] is None or not os.path.exists(best_path):
        save_best()  # sin validación: el EMA final
    return st


# ============================================================================ muestreo
def _finite(x):
    if not torch.isfinite(x).all():
        raise FloatingPointError("salida no finita del modelo")


def _samples_per_chunk(B, H, W, S):
    return max(1, min(S, (1 << 22) // max(1, B * H * W)))  # ≈4M píxeles de estado por bloque


@torch.no_grad()
def sample_masks(model, cfg, img, S, gen, T=None, k=None, traj=False):
    """S máscaras bool [B,S,H,W]; prob [B,H,W] (solo la U-Net determinista) y, si traj, la máscara final estimada
    (x̂1) en cada paso de la PRIMERA muestra."""
    model.eval()
    B, _, H, W = img.shape
    kind = model.kind
    if kind == "det":
        with amp():
            lg = model(img).float()
        _finite(lg)
        m = lg[:, 0] > 0
        return m[:, None], torch.sigmoid(lg[:, 0]), ([m] if traj else [])
    if kind == "pun":
        with amp():
            feat = model.features(img)
            mp, lp = model.gauss(model.prior, model.prior_out, img)
        outs = []
        for _ in range(S):
            z = mp + lp.exp() * torch.randn(mp.shape, generator=gen, device=mp.device)
            with amp():
                lg = model.logits(feat, z).float()
            _finite(lg)
            outs.append(lg[:, 0] > 0)
        M = torch.stack(outs, 1)
        return M, None, ([M[:, 0]] if traj else [])
    if kind == "ssn":
        with amp():
            mu, d, P = model.params(img)
        _finite(mu)
        outs, Sc = [], _samples_per_chunk(B, H, W, S)
        for s0 in range(0, S, Sc):
            eta = model.rsample(mu, d, P, min(Sc, S - s0), gen)
            outs.append((eta[:, :, 1] > eta[:, :, 0]).transpose(0, 1))
        M = torch.cat(outs, 1)
        return M, None, ([M[:, 0]] if traj else [])
    ests = []
    if kind == "fssn":
        n = int(T or model.n_steps)
        with amp():
            loc = model.base(img)
        _finite(loc)
    elif kind == "shared":
        n = int(T or model.n_steps)
    else:  # caminito: el tronco se calcula UNA vez
        kk = int(k or 1)
        n = model.n_steps * kk
        with amp():
            feats = model.features(img)
    Sc, outs = _samples_per_chunk(B, H, W, S), []
    for s0 in range(0, S, Sc):
        m = min(Sc, S - s0)
        if kind == "fssn":
            L = loc.repeat(m, 1, 1, 1)
            u = L + model.base_std * torch.randn(L.shape, generator=gen, device=L.device)
            x = u.clone()
            for i in range(n):
                t = torch.full((m * B,), i / n, device=img.device)
                with amp():
                    lg = model.flow(x, t).float()
                _finite(lg)
                p = lg.softmax(1)
                x = x + (p - u) / n  # Euler con v = softmax(f(x,t)) - u  (campo "categorical" de Flow-SSN)
                if traj and s0 == 0:
                    ests.append(p[:B, 1] > p[:B, 0])
            outs.append((x[:, 1] > x[:, 0]).view(m, B, H, W))
        else:
            s = torch.randn((m * B, 1, H, W), generator=gen, device=img.device)
            im = img.repeat(m, 1, 1, 1) if kind == "shared" else None
            fr = None
            if kind == "cam":  # (si varias cabezas leen el mismo sitio, sus features se repiten una sola vez)
                rep, fr = {}, []
                for f in feats:
                    if id(f) not in rep:
                        rep[id(f)] = f.repeat(m, 1, 1, 1)
                    fr.append(rep[id(f)])
            for i in range(n):
                t = torch.full((m * B,), i / n, device=img.device)
                with amp():
                    o = model.step(s, t, im) if kind == "shared" else model.heads[i // kk](fr[i // kk], s, t)
                o = o.float()
                _finite(o)
                mh = torch.tanh(0.5 * o)          # x̂1 en [-1, 1]
                s = s + (mh - s) / (n - i)        # = s + dt (x̂1 - s)/(1 - t), dt = 1/n
                if traj and s0 == 0:
                    ests.append(mh[:B, 0] > 0)
            outs.append((s[:, 0] > 0).view(m, B, H, W))
    return torch.cat(outs, 0).transpose(0, 1), None, ests


# ============================================================================ métricas y evaluación
def _iou(X, Y):
    """X [B,m,P], Y [B,n,P] (float 0/1) -> IoU [B,m,n]; vacío contra vacío = 1 (convención estándar)."""
    inter = torch.bmm(X, Y.transpose(1, 2))
    union = X.sum(-1)[:, :, None] + Y.sum(-1)[:, None, :] - inter
    return torch.where(union > 0, inter / union.clamp_min(1e-9), torch.ones_like(inter))


def _hm(iou, rect):
    """HM-IoU. rect=True: emparejamiento rectangular S x n (protocolo Flow-SSN); False: anotaciones replicadas
    hasta max(S, n) (protocolo de Kohl et al. / PHiSeg)."""
    from scipy.optimize import linear_sum_assignment
    S, n = iou.shape
    if rect:
        r, c = linear_sum_assignment(-iou)
        return float(iou[r, c].mean())
    M = max(S, n)
    mat = iou[np.arange(M) % S][:, np.arange(M) % n]
    r, c = linear_sum_assignment(-mat)
    return float(mat[r, c].mean())


METRIC_INFO = {  # clave: (nombre, mayor es mejor)
    "ged16": ("GED (16 muestras)", False), "ged100": ("GED (100 muestras)", False),
    "hm_rep16": ("HM-IoU (16, replicado)", True), "hm_rect16": ("HM-IoU (16, rectangular)", True),
    "hm_rep100": ("HM-IoU (100, replicado)", True), "hm_rect100": ("HM-IoU (100, rectangular)", True),
    "div16": ("Diversidad (16)", None), "div100": ("Diversidad (100)", None),
    "dice_fssn": ("Dice (protocolo Flow-SSN)", True), "dice_ne": ("Dice (consenso no vacío)", True),
    "dice_exp": ("Dice esperado (muestra vs. anotador)", True), "ncc": ("NCC incertidumbre vs. desacuerdo", True),
    "brier": ("Brier vs. etiqueta suave", False), "soft_dice": ("Dice suave (mapa de probabilidad)", True),
    "ece": ("ECE (región)", False),
}


def _pick_examples(cands, n):
    if not cands:
        return None
    keys = cands[0].keys()
    allc = {k: np.concatenate([c[k] for c in cands]) for k in keys if cands[0][k] is not None}
    score = allc.pop("_score")
    sel = np.sort(np.argsort(-score, kind="stable")[:n])
    return {k: v[sel] for k, v in allc.items()}


def _eval_batch(model, cfg, data, X, A, NR, D, i0, i1, S_req, S_eval, det, gen, T, k, light, want_traj,
                keep_cand, nb=10, eps=1e-8):
    """Métricas de un lote de imágenes. Todo se devuelve en un dict y se agrega fuera solo si el lote terminó
    (así, si falta memoria a mitad de camino, el lote se repite con menos imágenes sin duplicar nada)."""
    out = dict(per={}, ece=None, any=None, g=0.0, dfp=0.0, dpix=0.0, cand=None)

    def add(key, vals):
        out["per"].setdefault(key, []).extend(vals.float().cpu().tolist() if torch.is_tensor(vals) else list(vals))

    img = data.norm(X[i0:i1])
    a, nr = A[i0:i1].bool(), NR[i0:i1]
    Smax = max(S_eval)
    Mk, prob, ests = sample_masks(model, cfg, img, Smax, gen, T, k, traj=want_traj and not light)
    B = img.shape[0]
    Mf, Yf = Mk.flatten(2).float(), a.flatten(2).float()
    V = (torch.arange(a.shape[1], device=a.device)[None] < nr[:, None]).float()
    w = V / nr[:, None].float()
    d_yy = ((1 - _iou(Yf, Yf)) * w[:, :, None] * w[:, None, :]).sum((1, 2))
    for S in S_eval:
        Ms = Mf[:, :S]
        iou_sy = _iou(Ms, Yf)
        d_sy = ((1 - iou_sy).mean(1) * w).sum(1)
        d_ss = (1 - _iou(Ms, Ms)).mean((1, 2))
        ged = 2 * d_sy - d_ss - d_yy
        names = S_req if det else (S,)
        for sn in names:
            add(f"ged{sn}", ged)
            add(f"div{sn}", d_ss)
        if not light:
            isy, nrs = iou_sy.cpu().numpy(), nr.cpu().numpy()
            rep = [_hm(isy[b, :, :nrs[b]], False) for b in range(B)]
            rect = [_hm(isy[b, :, :nrs[b]], True) for b in range(B)]
            for sn in names:
                add(f"hm_rep{sn}", rep)
                add(f"hm_rect{sn}", rect)
    if light:
        return out
    cnt = (Yf * V[:, :, None]).sum(1)
    cons = cnt > nr[:, None].float() / 2          # mayoría estricta de los anotadores
    ybar = cnt / nr[:, None].float()               # etiqueta suave
    maj = Mf.mean(1) > 0.5                         # mayoría estricta de las muestras
    inter = (maj & cons).sum(1).float()
    dice = (2 * inter + eps) / (maj.sum(1).float() + cons.sum(1).float() + eps)
    ne = cons.any(1)
    add("dice_fssn", dice)
    add("dice_ne", torch.where(ne, dice, torch.full_like(dice, float("nan"))))
    Me = Mf[:, :min(16, Smax)]
    dm = (2 * torch.bmm(Me, Yf.transpose(1, 2)) + eps) / (Me.sum(-1)[:, :, None] + Yf.sum(-1)[:, None, :] + eps)
    add("dice_exp", (dm.mean(1) * w).sum(1))
    phat = prob.flatten(1).float() if prob is not None else Mf.mean(1)
    add("brier", ((phat - ybar) ** 2).mean(1))
    add("soft_dice", (2 * (phat * ybar).sum(1) + eps) / (phat.sum(1) + ybar.sum(1) + eps))
    up, ua = phat * (1 - phat), ybar * (1 - ybar)
    upc, uac = up - up.mean(1, keepdim=True), ua - ua.mean(1, keepdim=True)
    sp, sa = upc.pow(2).mean(1).sqrt(), uac.pow(2).mean(1).sqrt()
    ncc = (upc * uac).mean(1) / (sp * sa).clamp_min(1e-12)
    ncc = torch.where(sa > 1e-9, torch.where(sp > 1e-9, ncc, torch.zeros_like(ncc)),
                      torch.full_like(ncc, float("nan")))
    add("ncc", ncc)
    reg = (ybar > 0) | (phat > 0)
    bi = (phat * nb).long().clamp(max=nb - 1)[reg]
    out["ece"] = (torch.bincount(bi, minlength=nb).double(), torch.bincount(bi, weights=phat[reg].double(), minlength=nb),
                  torch.bincount(bi, weights=ybar[reg].double(), minlength=nb))
    add("nr", nr)
    add("cons_ne", ne)
    out["g"] = float(cons.sum())
    if D is not None:
        dd = D[i0:i1].flatten(1).float()
        out["dfp"], out["dpix"] = float((Mf.mean(1) * dd).sum()), float(dd.sum())
    if ests:
        out["any"] = ([float((e.flatten(1) & cons).sum()) for e in ests], [float(e.flatten(1).sum()) for e in ests])
    if keep_cand:
        dis = ((ybar > 0) & (ybar < 1)).sum(1).float() + 0.001 * cons.sum(1).float()
        out["cand"] = dict(_score=dis.cpu().numpy(), img=X[i0:i1].float().cpu().numpy(), ann=a.cpu().numpy(),
                           nr=nr.cpu().numpy(), samples=Mk[:, :8].cpu().numpy(),
                           prob=phat.view(B, data.H, data.W).cpu().numpy(),
                           traj=torch.stack(ests, 1).cpu().numpy() if ests else None)
    return out


@torch.no_grad()
def evaluate(model, cfg, data, split="te", S_list=(16, 100), T=None, k=None, max_images=None, bs=None, seed=1234,
             light=False, want_traj=True, n_examples=12):
    """Todas las métricas por imagen. Devuelve (resumen, arreglos por imagen, ejemplos).
    Si la GPU se queda sin memoria, repite el lote con la mitad de imágenes (y así hasta 1)."""
    X, A, NR, D = data.split(split)
    N = X.shape[0] if max_images is None else min(X.shape[0], int(max_images))
    det = model.kind == "det"
    S_req = tuple(sorted(int(s) for s in S_list))
    S_eval = (1,) if det else S_req
    bs = int(bs or cfg.get("eval_bs", 16))
    gen = torch.Generator(device=DEV).manual_seed(seed)
    per, cands = {}, []
    nb = 10
    ece = [torch.zeros(nb, dtype=torch.float64, device=DEV) for _ in range(3)]
    any_tp = any_p = None
    g_tot, dfp, dpix = 0.0, 0.0, 0.0
    i0 = 0
    while i0 < N:
        _check_stop()
        report(ev_done=i0, ev_total=N)
        i1 = min(N, i0 + bs)
        try:
            out = _eval_batch(model, cfg, data, X, A, NR, D, i0, i1, S_req, S_eval, det, gen, T, k, light, want_traj,
                              bool(n_examples) and i0 < 64, nb)
        except torch.cuda.OutOfMemoryError:
            if bs <= 1:
                raise
            torch.cuda.empty_cache()
            bs = max(1, bs // 2)
            continue
        for key, v in out["per"].items():
            per.setdefault(key, []).extend(v)
        if out["ece"] is not None:
            for acc, add in zip(ece, out["ece"]):
                acc += add
        if out["any"] is not None:
            tp, pp = out["any"]
            if any_tp is None:
                any_tp, any_p = np.zeros(len(tp)), np.zeros(len(tp))
            m = min(len(any_tp), len(tp))
            any_tp[:m] += np.asarray(tp[:m])
            any_p[:m] += np.asarray(pp[:m])
        g_tot, dfp, dpix = g_tot + out["g"], dfp + out["dfp"], dpix + out["dpix"]
        if out["cand"] is not None:
            cands.append(out["cand"])
        i0 = i1
    res = {}
    for key, v in per.items():
        if key in ("nr", "cons_ne"):
            continue
        arr = np.asarray(v, np.float64)
        res[key] = float(np.nanmean(arr)) if np.isfinite(arr).any() else float("nan")
    if not light:
        ece_n, ece_p, ece_y = ece
        tot = float(ece_n.sum())
        res["ece"] = float((ece_n / max(tot, 1) * (ece_p / ece_n.clamp_min(1) - ece_y / ece_n.clamp_min(1)).abs()).sum())
        res["anytime_dice"] = ([float(2 * any_tp[j] / max(any_p[j] + g_tot, 1)) for j in range(len(any_tp))]
                               if any_tp is not None else None)
        res["decoy_fp"] = dfp / dpix if dpix > 0 else None
    res.update(S_list=list(S_req), n_images=int(N), split=split)
    per_arrays = {k2: np.asarray(v, np.float32) for k2, v in per.items()}
    return res, per_arrays, _pick_examples(cands, n_examples) if cands else None


def _count_macs(fn, modules):
    tot = [0]

    def hconv(m, i, o):
        tot[0] += o.numel() * (m.in_channels // m.groups) * m.kernel_size[0] * m.kernel_size[1]

    def hlin(m, i, o):
        tot[0] += o.numel() * m.in_features

    def hatt(m, i, o):
        B, C, H, W = o.shape
        tot[0] += 2 * B * (H * W) ** 2 * C  # QK^T y AV

    hs = []
    for m in modules:
        if isinstance(m, nn.Conv2d):
            hs.append(m.register_forward_hook(hconv))
        elif isinstance(m, nn.Linear):
            hs.append(m.register_forward_hook(hlin))
        elif isinstance(m, TAttn):
            hs.append(m.register_forward_hook(hatt))
    try:
        fn()
    finally:
        for h in hs:
            h.remove()
    return tot[0]


def amp_name():
    if DEV.type != "cuda":
        return "float32" if not AMP_ON else str(AMP_DTYPE).replace("torch.", "")
    return "float32" if _FORCE_FP32[0] else str(AMP_DTYPE).replace("torch.", "")


@torch.no_grad()
def measure_cost(model, cfg, data, T=None, k=None, S_list=(16, 100), lat_images=16, latency=True):
    """MACs por imagen (1a muestra y cada muestra extra) y latencia real en ms por imagen para S muestras.
    latency=False: solo MACs (la latencia no sirve si hay otros procesos usando la misma GPU)."""
    img1 = data.norm(data.xte[:1])
    gen = torch.Generator(device=DEV).manual_seed(0)
    mods = list(model.modules())
    det = model.kind == "det"
    m1 = _count_macs(lambda: sample_masks(model, cfg, img1, 1, gen, T, k), mods)
    extra = 0 if det else _count_macs(lambda: sample_masks(model, cfg, img1, 2, gen, T, k), mods) - m1
    if model.kind == "ssn":
        add = model.extra_macs(data.H, data.W)
        m1, extra = m1 + add, extra + add
    out = dict(params=int(sum(p.numel() for p in model.parameters())), macs_first=int(m1), macs_extra=int(extra))
    n_img = int(lat_images)
    for S in S_list:
        Se = 1 if det else int(S)
        out[f"macs{S}"] = int(m1 + (Se - 1) * extra)
        out[f"ms{S}"] = float("nan")
        while latency and n_img >= 1:
            imgs = data.norm(data.xte[:n_img])
            try:
                # Calentamiento con EXACTAMENTE las mismas formas que la medición: con cudnn.benchmark, la primera
                # llamada con cada forma nueva incluye el autoajuste de algoritmos y no debe contarse.
                sample_masks(model, cfg, imgs, Se, gen, T, k)
                sync()
                ts, t_all = [], time.time()
                while True:  # mediana de varias repeticiones (una sola si cada llamada ya tarda > 2 s)
                    t0 = time.time()
                    sample_masks(model, cfg, imgs, Se, gen, T, k)
                    sync()
                    ts.append(time.time() - t0)
                    if ts[0] > 2.0 or len(ts) >= 10 or (len(ts) >= 3 and time.time() - t_all >= 0.3):
                        break
                out[f"ms{S}"] = float(np.median(ts)) / imgs.shape[0] * 1000
                break
            except torch.cuda.OutOfMemoryError:
                imgs = None
                torch.cuda.empty_cache()
                n_img //= 2
    if DEV.type == "cuda":
        out["gpu"] = torch.cuda.get_device_name()
    out["latency_isolated"] = bool(latency)
    return out


# ============================================================================ experimentos y cola
# Candado por experimento con "latido": permite correr dos o más sesiones de Colab sobre la misma carpeta de Drive
# sin que dos sesiones entrenen lo mismo. Si una sesión se corta, su candado caduca solo a los ~10 minutos.
SESSION_ID = f"{socket.gethostname()}-{os.getpid()}"
LOCK_STALE_S = 5 * 60
HEARTBEAT_S = 30


def run_dir_of(root, cfg):
    return os.path.join(root, "runs", cfg["dataset"], cfg["name"])


def _lock_file(rdir):
    return os.path.join(rdir, "lock.json")


def lock_owner(rdir):
    """(dueño, segundos desde su último latido) o (None, None) si no hay candado."""
    try:
        with open(_lock_file(rdir)) as f:
            info = json.load(f)
        return info.get("owner"), time.time() - float(info.get("t", 0))
    except Exception:  # noqa: BLE001
        return None, None


def _pid_alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except Exception:  # noqa: BLE001
        return True
    return True


def locked_by_other(rdir):
    """True si otra sesión VIVA tiene el experimento. Un candado de un proceso muerto en esta misma máquina (p. ej.
    tras reiniciar el entorno) no cuenta; el de otra máquina caduca si deja de latir ~5 minutos."""
    owner, age = lock_owner(rdir)
    if owner is None or owner == SESSION_ID or age is None or age >= LOCK_STALE_S:
        return False
    host, _, pid = owner.rpartition("-")
    if host == socket.gethostname() and pid.isdigit() and not _pid_alive(int(pid)):
        return False
    return True


class _Heartbeat:
    def __init__(self, rdir):
        self.rdir, self.ev = rdir, threading.Event()
        self.th = threading.Thread(target=self._loop, daemon=True)

    def beat(self):
        p = _lock_file(self.rdir)
        tmp = f"{p}.{SESSION_ID}.tmp"
        try:
            with open(tmp, "w") as f:
                json.dump(dict(owner=SESSION_ID, t=time.time(), host=socket.gethostname()), f)
            os.replace(tmp, p)
        except Exception:  # noqa: BLE001
            pass

    def _loop(self):
        while not self.ev.wait(HEARTBEAT_S):
            self.beat()

    def start(self):
        self.beat()
        self.th.start()
        return self

    def stop(self):
        self.ev.set()
        try:
            if lock_owner(self.rdir)[0] == SESSION_ID:
                os.remove(_lock_file(self.rdir))
        except Exception:  # noqa: BLE001
            pass


def run_experiment(method, dataset, seed, data, root, preset="paper", extra=None, concurrent=False):
    """Entrena (o reanuda) y evalúa un experimento. concurrent=True: puede haber otros procesos en la misma GPU, así
    que no se mide latencia aquí (la mide aparte el banco de costos, aislado). Devuelve 'terminado', 'hecho',
    'otra sesión', 'interrumpido', 'sin memoria' o 'error'."""
    cfg = make_cfg(method, dataset, seed, preset, extra)
    rdir = run_dir_of(root, cfg)
    os.makedirs(rdir, exist_ok=True)
    variants = eval_variants(cfg)
    if (all(os.path.exists(os.path.join(rdir, f"results{v['tag']}.json")) for v in variants)
            and not _val_T_missing(rdir, cfg)):
        return "hecho"
    if locked_by_other(rdir):
        return "otra sesión"
    hb = _Heartbeat(rdir).start()
    time.sleep(0.5)
    if lock_owner(rdir)[0] != SESSION_ID:  # otra sesión lo tomó al mismo tiempo
        hb.ev.set()
        return "otra sesión"
    _FORCE_FP32[0] = False
    try:
        trained = _is_trained_dir(rdir) and os.path.exists(os.path.join(rdir, "config.json"))
        if not trained:  # una corrida ya entrenada conserva su config.json original (solo se agregan evaluaciones)
            _atomic_json(dict(cfg, lib_version=__version__, data_meta=data.meta), os.path.join(rdir, "config.json"))
        logf = open(os.path.join(rdir, "log.txt"), "a")
    except BaseException:
        hb.stop()
        raise

    def log(msg):
        line = f"[{dataset}/{cfg['name']}] {msg}"
        print(line, flush=True)
        logf.write(time.strftime("%H:%M:%S ") + line + "\n")
        logf.flush()

    try:
        torch.manual_seed(int(cfg["seed"]))
        np.random.seed(int(cfg["seed"]))
        if DEV.type == "cuda":
            torch.cuda.manual_seed_all(int(cfg["seed"]))
        model = build_model(cfg, data.C).to(DEV)
        done_path = os.path.join(rdir, "train_done.json")
        if os.path.exists(done_path) and os.path.exists(os.path.join(rdir, "best.pt")):
            with open(done_path) as f:
                st = json.load(f)  # entrenamiento ya terminado: solo faltan evaluaciones
            _FORCE_FP32[0] = bool(st.get("fp32", False))
        elif _is_trained_dir(rdir):  # (v2.5) ya evaluada pero sin train_done.json: nunca se reentrena
            st = _state_from_results(rdir)
            _FORCE_FP32[0] = bool(st.get("fp32", False))
        else:
            log(f"{cfg['model']} | {sum(p.numel() for p in model.parameters()):,} parámetros | {cfg['iters']} "
                f"iteraciones | lote {cfg['bs']}")
            st = train(model, cfg, data, rdir, log)
            _atomic_json(st, done_path)
        best = torch.load(os.path.join(rdir, "best.pt"), map_location=DEV, weights_only=False)
        model.load_state_dict(best["model"])
        model.eval()
        val_k = None
        if model.kind == "cam":  # GED de validación con cada k de subpasos: para elegir k sin mirar la prueba
            vk_path = os.path.join(rdir, "val_k.json")
            val_k = {}
            if os.path.exists(vk_path):
                with open(vk_path) as f:
                    val_k = json.load(f)
            ks = sorted({int(v["k"]) for v in variants if v.get("k")})
            miss = [kk for kk in ks if str(kk) not in val_k]
            if miss:  # (las corridas de la v2.3 ya tienen 1, 2 y 4: solo se agrega lo que falta, p. ej. k=8)
                report(force=True, phase="val_k")
                for kk in miss:
                    val_k[str(kk)] = validate(model, cfg, data, kk)
                val_k = {str(kk): val_k[str(kk)] for kk in sorted(int(x) for x in val_k)}
                _atomic_json(val_k, vk_path)
        t_miss = _val_T_missing(rdir, cfg)
        if t_miss:  # (v2.5) GED de validación con cada T de inferencia: para elegir T de FM y Flow-SSN sin mirar la prueba
            val_T = _read_val_T(rdir)
            report(force=True, phase="val_T")
            log(f"GED de validación con T = {', '.join(str(T) for T in t_miss)} (para elegir T sin mirar la prueba)...")
            for T in t_miss:
                try:
                    val_T[str(T)] = validate(model, cfg, data, 1, T=T)
                except FloatingPointError:
                    if _FORCE_FP32[0]:
                        raise
                    log("salida no finita en baja precisión: repito la validación en float32")
                    _FORCE_FP32[0] = True
                    val_T[str(T)] = validate(model, cfg, data, 1, T=T)
            val_T = {str(t): val_T[str(t)] for t in sorted(int(x) for x in val_T)}
            _atomic_json(val_T, _val_T_path(rdir))
            log("GED de validación por T: " + ", ".join(f"T={t} {v:.4f}" for t, v in val_T.items()))
        for v in variants:
            path = os.path.join(rdir, f"results{v['tag']}.json")
            if os.path.exists(path):
                continue
            desc = (f" T={v['T']}" if v.get("T") else "") + (f" k={v['k']}" if v.get("k") else "")
            log(f"evaluando{desc} con S={list(v['S'])} en {data.N['te'] if not cfg.get('max_test') else cfg['max_test']}"
                " imágenes de prueba...")
            report(force=True, phase="eval", variant=v["tag"] or "principal",
                   n_var=len(variants), i_var=variants.index(v) + 1, ev_done=0)
            t0 = time.time()
            try:
                res, per, ex = evaluate(model, cfg, data, "te", v["S"], v.get("T"), v.get("k"),
                                        max_images=cfg.get("max_test"))
            except FloatingPointError:
                if _FORCE_FP32[0]:
                    raise
                log("salida no finita en baja precisión: repito la evaluación en float32")
                _FORCE_FP32[0] = True
                res, per, ex = evaluate(model, cfg, data, "te", v["S"], v.get("T"), v.get("k"),
                                        max_images=cfg.get("max_test"))
            eval_min = (time.time() - t0) / 60
            res.update(measure_cost(model, cfg, data, v.get("T"), v.get("k"), v["S"], latency=not concurrent))
            res.update(dataset=dataset, method=method, tag=v["tag"], config=method + v["tag"], seed=int(cfg["seed"]),
                       T=v.get("T"), k=v.get("k"), train_minutes=st["train_s"] / 60, val_minutes=st["val_s"] / 60,
                       eval_minutes=eval_min, it_per_s=st["it"] / max(st["train_s"], 1e-9), iters=st["it"],
                       best_it=st["best_it"], best_val_ged=st["best"], val_hist=st["hist"], train_mem=st["mem"],
                       rescues=st["rescues"], fp32=_FORCE_FP32[0], version=__version__, preset=preset, cfg=cfg,
                       val_ged_k=val_k, amp=amp_name(), concurrent=bool(concurrent),
                       gpu=torch.cuda.get_device_name() if DEV.type == "cuda" else "CPU")
            np.savez_compressed(os.path.join(rdir, f"perimage{v['tag']}.npz"), **per)
            if ex is not None and v["tag"] == "":
                np.savez_compressed(os.path.join(rdir, "examples.npz"), **ex)
            _atomic_json(res, path)
            sm = max(v["S"])
            lat = f" y {res[f'ms{sm}']:.1f} ms" if _num(res.get(f"ms{sm}")) else ""
            log(f"GED({sm}) {res.get(f'ged{sm}', float('nan')):.4f} | HM-IoU rect({sm}) "
                f"{res.get(f'hm_rect{sm}', float('nan')):.3f} | Dice {res['dice_fssn']:.3f} | NCC {res['ncc']:.3f} | "
                f"{res[f'macs{sm}'] / 1e9:.2f} GMACs{lat} por imagen ({sm} muestras)")
        ck = os.path.join(rdir, "ckpt.pt")
        if not cfg.get("keep_ckpt") and os.path.exists(ck):
            os.remove(ck)  # ya no hace falta (queda best.pt): ahorra espacio en Drive
        return "terminado"
    except Interrupted:
        log("detenido a pedido; se retoma la próxima vez desde el último checkpoint")
        return "interrumpido"
    except torch.cuda.OutOfMemoryError as e:  # sin memoria aun partiendo el lote: no es un error del experimento
        log(f"sin memoria en la GPU ({str(e).splitlines()[0][:120]}); se reintenta cuando haya memoria libre")
        torch.cuda.empty_cache()
        return "sin memoria"
    except Exception as e:  # noqa: BLE001 — un error no detiene la cola
        with open(os.path.join(rdir, "error.txt"), "a") as f:
            f.write(time.strftime("%Y-%m-%d %H:%M:%S\n") + traceback.format_exc() + "\n")
        log(f"ERROR: {e!r} (detalle en error.txt; se reintenta la próxima vez)")
        if DEV.type == "cuda" and isinstance(e, torch.cuda.OutOfMemoryError):
            torch.cuda.empty_cache()
        return "error"
    finally:
        logf.close()
        hb.stop()
        if DEV.type == "cuda":
            torch.cuda.empty_cache()


def _is_trained_dir(rdir):
    """Entrenamiento terminado: best.pt y train_done.json, o best.pt y results.json (una corrida ya evaluada nunca se
    vuelve a entrenar, aunque le falte train_done.json)."""
    if not os.path.exists(os.path.join(rdir, "best.pt")):
        return False
    return os.path.exists(os.path.join(rdir, "train_done.json")) or os.path.exists(os.path.join(rdir, "results.json"))


def _state_from_results(rdir):
    """Estado de entrenamiento reconstruido de results.json (para corridas sin train_done.json)."""
    with open(os.path.join(rdir, "results.json")) as f:
        r = json.load(f)
    return dict(it=int(r.get("iters") or 0), train_s=60.0 * float(r.get("train_minutes") or 0.0),
                val_s=60.0 * float(r.get("val_minutes") or 0.0), best=r.get("best_val_ged"), best_it=r.get("best_it"),
                hist=r.get("val_hist") or [], mem=r.get("train_mem"), fp32=bool(r.get("fp32", False)),
                rescues=int(r.get("rescues") or 0))


def is_trained(root, dataset, method, seed, preset="paper", extra=None):
    """True si el entrenamiento ya terminó (solo faltarían evaluaciones, p. ej. una variante nueva de k)."""
    return _is_trained_dir(run_dir_of(root, make_cfg(method, dataset, seed, preset, extra)))


def run_state(root, dataset, method, seed, preset="paper", extra=None):
    cfg = make_cfg(method, dataset, seed, preset, extra)
    rdir = run_dir_of(root, cfg)
    tags = [v["tag"] for v in eval_variants(cfg)]
    n_done = sum(os.path.exists(os.path.join(rdir, f"results{t}.json")) for t in tags)
    t_miss = _val_T_missing(rdir, cfg)
    if n_done == len(tags) and not t_miss:
        return "hecho", ""
    if locked_by_other(rdir):
        return "otra sesión", f"latido hace {lock_owner(rdir)[1]:.0f} s"
    if _is_trained_dir(rdir):
        miss = [(t or ("k=1" if cfg["model"] == "cam" else "principal")).lstrip("_")
                for t in tags if not os.path.exists(os.path.join(rdir, f"results{t}.json"))]
        if t_miss:
            miss.append("GED de validación con T = " + ", ".join(str(T) for T in t_miss))
        return "evaluando", f"ya entrenado; faltan {', '.join(miss)}"
    pj = os.path.join(rdir, "progress.json")
    if os.path.exists(pj):
        try:
            with open(pj) as f:
                it = int(json.load(f)["it"])
            if it >= int(cfg["iters"]):
                return "evaluando", f"{n_done}/{len(tags)} variantes"
            return "en curso", f"it {it}/{cfg['iters']}"
        except Exception:  # noqa: BLE001
            return "en curso", "?"
    if os.path.exists(os.path.join(rdir, "error.txt")):
        return "error", "ver error.txt"
    return "pendiente", ""


def status(root, queue, preset="paper", extra=None):
    rows = [(ds, m, s) + run_state(root, ds, m, s, preset, extra) for ds, m, s in queue]
    n_done = sum(r[3] == "hecho" for r in rows)
    print(f"{n_done}/{len(rows)} entrenamientos terminados (cada uno incluye sus variantes de inferencia)")
    w = max(len(r[1]) for r in rows) if rows else 10
    for ds, m, s, st, info in rows:
        print(f"  {ds:8s} {m:{w}s} semilla {s}  {st:10s} {info}")
    return rows


def run_queue(queue, root, data_paths, preset="paper", max_hours=None, extra=None, wait_s=120):
    """queue: lista de (dataset, método, semilla). Salta lo terminado y reanuda lo interrumpido. Si otra sesión de
    Colab está corriendo un experimento (misma carpeta de Drive), lo salta y vuelve a revisarlo al final."""
    t_start = time.time()
    cache, missing = {}, set()
    pending = list(queue)
    while pending:
        others = []
        for ds, m, s in pending:
            if ds not in data_paths:
                if ds not in missing:
                    print(f"(sin datos para '{ds}': se saltan sus experimentos)")
                    missing.add(ds)
                continue
            state = run_state(root, ds, m, s, preset, extra)[0]
            if state == "hecho":
                continue
            if state == "otra sesión":
                others.append((ds, m, s))
                continue
            if max_hours and (time.time() - t_start) / 3600 > max_hours:
                print("Se alcanzó el límite de horas de esta sesión; vuelve a correr la celda para continuar.")
                return
            if ds not in cache:
                cache.clear()
                if DEV.type == "cuda":
                    torch.cuda.empty_cache()
                cache[ds] = Data(data_paths[ds])
                print(cache[ds], flush=True)
            if run_experiment(m, ds, s, cache[ds], root, preset, extra) == "otra sesión":
                others.append((ds, m, s))
        if not others:
            break
        if max_hours and (time.time() - t_start) / 3600 > max_hours:
            break
        names = ", ".join(f"{d}/{m}_s{s}" for d, m, s in others[:4]) + (" ..." if len(others) > 4 else "")
        print(f"Quedan {len(others)} experimentos tomados por otra sesión ({names}). Reviso de nuevo en "
              f"{wait_s // 60} min; si esa sesión se cortó, se retoman solos a los ~{LOCK_STALE_S // 60} min.", flush=True)
        time.sleep(wait_s)
        pending = others
    print("Cola terminada (o pausada).")


# ============================================================================ banco de costos (aislado, por GPU)
# Latencia, it/s y memoria solo valen si el modelo tiene la GPU para él solo. Como ahora corren varios experimentos a
# la vez, esos números se miden aparte: un proceso, sin nadie más en la GPU, una vez por tipo de GPU y dataset.
def gpu_name():
    return torch.cuda.get_device_name() if DEV.type == "cuda" else "CPU"


def gpu_mem_gb():
    return torch.cuda.get_device_properties(0).total_memory / 2 ** 30 if DEV.type == "cuda" else 0.0


def gpu_tag(name=None, mem_gb=None):
    name = gpu_name() if name is None else name
    mem_gb = gpu_mem_gb() if mem_gb is None else mem_gb
    t = re.sub(r"[^A-Za-z0-9]+", "_", name.replace("NVIDIA", "")).strip("_") or "GPU"
    return f"{t}_{int(round(mem_gb))}GB" if mem_gb else t


def bench_file(root, dataset, tag=None):
    return os.path.join(root, "costos", tag or gpu_tag(), f"{dataset}.json")


def load_bench(root):
    """{tag_gpu: {dataset: contenido}} con todo lo medido en esta carpeta."""
    out = {}
    for p in sorted(glob.glob(os.path.join(root, "costos", "*", "*.json"))):
        try:
            with open(p) as f:
                out.setdefault(os.path.basename(os.path.dirname(p)), {})[os.path.basename(p)[:-5]] = json.load(f)
        except Exception:  # noqa: BLE001
            pass
    return out


def _bench_train(model, cfg, data, warm=8, steps=25):
    """it/s y memoria de entrenamiento con el MISMO paso que train(): lote con aumentos, pérdida, recorte, AdamW y EMA."""
    iters = int(cfg["iters"])
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["wd"]))
    sched = _make_sched(opt, max(1, min(int(cfg["warmup"]), iters // 10)), iters)
    scaler = _make_scaler()
    gen = torch.Generator().manual_seed(0)
    ema = EMA(model, cfg["ema"])
    model.train()
    it_ref = iters // 2  # un paso "normal" (p. ej., SSN ya terminó su arranque solo con la media)
    st = dict(micro=1)
    out = dict(bs=int(cfg["bs"]), steps=int(steps))

    def one(i):
        img, A, nr = data.batch(gen, int(cfg["bs"]))
        use_sc = scaler is not None and scaler.is_enabled() and not _FORCE_FP32[0]
        while True:
            opt.zero_grad(set_to_none=True)
            try:
                lv = _grad_step(model, cfg, img, A, nr, gen, it_ref, st["micro"], scaler if use_sc else None)
                break
            except torch.cuda.OutOfMemoryError:
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                if st["micro"] >= int(cfg["bs"]):
                    raise
                st["micro"] *= 2
        if math.isfinite(lv):
            _opt_step(model, opt, scaler, use_sc, float(cfg["clip"]))
            ema.update(model, it_ref + i)
        sched.step()

    cuda = DEV.type == "cuda"
    for i in range(2):
        _check_stop()
        one(i)
    if cuda:
        sync()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
    one(2)
    if cuda:
        sync()
        peak = torch.cuda.max_memory_allocated()
        out.update(peak_mb=peak / 2 ** 20, act_mb=(peak - base) / 2 ** 20)
    for i in range(3, warm):
        one(i)
    sync()
    t0 = time.time()
    for i in range(steps):
        _check_stop()
        one(warm + i)
    sync()
    out.update(it_per_s=steps / max(time.time() - t0, 1e-9), micro=int(st["micro"]))
    if cuda:
        out["reserved_mb"] = torch.cuda.max_memory_reserved() / 2 ** 20
    del opt, ema, sched
    return out


def bench_dataset(root, dataset, data_path, methods, preset="paper", extra=None, log=print):
    """Mide (si falta) el costo de cada método en este dataset con la GPU para él solo. Reanudable por método."""
    path = bench_file(root, dataset)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    try:
        with open(path) as f:
            out = json.load(f)
    except Exception:  # noqa: BLE001
        out = {}
    out.update(gpu=gpu_name(), gpu_mem_gb=round(gpu_mem_gb(), 1), tag=gpu_tag(), torch=torch.__version__,
               amp=amp_name(), version=__version__, isolated=True)
    out.setdefault("methods", {})
    todo = [m for m in methods if m not in out["methods"]]
    todo_var = {}  # métodos ya medidos a los que les falta alguna variante de inferencia (p. ej. k=8 en la v2.4)
    for m in methods:
        if m in out["methods"]:
            have = out["methods"][m].get("variants") or {}
            vs = [v for v in eval_variants(make_cfg(m, dataset, 0, preset, extra)) if m + v["tag"] not in have]
            if vs:
                todo_var[m] = vs
    if not todo and not todo_var:
        return out
    data = Data(data_path)
    for m, vs in todo_var.items():
        report(force=True, phase="bench", dataset=dataset, method=m, i=0, n=len(todo) + len(todo_var))
        cfg = make_cfg(m, dataset, 0, preset, extra)
        _FORCE_FP32[0] = False
        torch.manual_seed(0)
        model = None
        try:
            model = build_model(cfg, data.C).to(DEV).eval()
            got = []
            for v in vs:
                _check_stop()
                c = measure_cost(model, cfg, data, v.get("T"), v.get("k"), v["S"])
                c["S_list"] = [int(x) for x in v["S"]]
                out["methods"][m].setdefault("variants", {})[m + v["tag"]] = c
                got.append(m + v["tag"])
        except Interrupted:
            raise
        except Exception as e:  # noqa: BLE001
            log(f"[costos {dataset}] {m}: no se pudieron medir sus variantes nuevas ({str(e).splitlines()[0][:150]})")
            del model
            continue
        out["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
        _atomic_json(out, path)
        log(f"[costos {dataset}] {m}: variantes nuevas medidas ({', '.join(got)})")
        del model
        if DEV.type == "cuda":
            torch.cuda.empty_cache()
    for i, m in enumerate(todo):
        report(force=True, phase="bench", dataset=dataset, method=m, i=i + 1, n=len(todo))
        cfg = make_cfg(m, dataset, 0, preset, extra)
        _FORCE_FP32[0] = False
        torch.manual_seed(0)
        if DEV.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        model = None
        try:
            model = build_model(cfg, data.C).to(DEV)
            r = dict(params=int(sum(p.numel() for p in model.parameters())), train=_bench_train(model, cfg, data),
                     iters=int(cfg["iters"]), variants={})
            model.eval()
            if DEV.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            for v in eval_variants(cfg):
                _check_stop()
                c = measure_cost(model, cfg, data, v.get("T"), v.get("k"), v["S"])
                c["S_list"] = [int(x) for x in v["S"]]
                r["variants"][m + v["tag"]] = c
        except Interrupted:
            raise
        except Exception as e:  # noqa: BLE001 — un método que falla no impide medir los demás
            log(f"[costos {dataset}] {m}: no se pudo medir ({str(e).splitlines()[0][:150]}); se reintenta la próxima vez")
            del model
            if DEV.type == "cuda":
                torch.cuda.empty_cache()
            continue
        if DEV.type == "cuda":
            r["infer_reserved_mb"] = torch.cuda.max_memory_reserved() / 2 ** 20
        r["bench_s"] = time.time() - t0
        out["methods"][m] = r
        out["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
        _atomic_json(out, path)
        tr = r["train"]
        log(f"[costos {dataset}] {m}: {tr['it_per_s']:.1f} it/s entrenando"
            + (f", {tr['reserved_mb'] / 1024:.1f} GB" if tr.get("reserved_mb") else "")
            + (f" (lote en {tr['micro']} partes)" if tr.get("micro", 1) > 1 else ""))
        del model
    del data
    if DEV.type == "cuda":
        torch.cuda.empty_cache()
    return out


# ============================================================================ varios experimentos a la vez
# Un modelo de 5M parámetros con lote 32 deja casi toda una GPU grande sin usar. run_parallel lanza cada experimento
# en su propio proceso y va agregando procesos mientras la GPU tenga tiempo libre y memoria (y haya CPU y RAM).
# Si la GPU es grande intenta además MPS de NVIDIA, que deja que los kernels de varios procesos corran a la vez.
WORK_DIR = os.environ.get("FLOWSEG_WORK_DIR", "/tmp/flowseg_work")  # disco local (no Drive): estados y logs
_EXIT = {"terminado": 0, "hecho": 0, "otra sesión": 10, "error": 11, "interrumpido": 12, "sin memoria": 13}
_EXIT_TXT = {10: "lo tomó otra sesión", 11: "error", 12: "detenido", 13: "sin memoria en la GPU", 14: "falló"}
# Unidades de cómputo de Colab por hora (aprox.; medidas por terceros en marzo de 2026, pueden cambiar; la tarifa
# real se ve en Colab → Recursos).
_COLAB_RATE = (("RTX PRO 6000", 8.71), ("L4", 1.71), ("T4", 1.19))


def colab_rate(name=None, mem_gb=None):
    name = gpu_name() if name is None else name
    mem_gb = gpu_mem_gb() if mem_gb is None else mem_gb
    if "A100" in name:
        return 7.52 if mem_gb > 60 else 5.40
    return next((v for k, v in _COLAB_RATE if k in name), None)


def _set_pdeathsig(parent_pid=None):
    """Si el proceso principal (el notebook) muere, este proceso recibe SIGTERM: no quedan procesos huérfanos."""
    try:
        import ctypes
        ctypes.CDLL(None, use_errno=True).prctl(1, signal.SIGTERM, 0, 0, 0)  # PR_SET_PDEATHSIG
    except Exception:  # noqa: BLE001
        return
    if parent_pid and os.getppid() != int(parent_pid):
        _STOP[0] = True


def worker_main(spec_path):
    """Punto de entrada de un proceso trabajador (lo lanza run_parallel)."""
    with open(spec_path) as f:
        spec = json.load(f)
    signal.signal(signal.SIGTERM, lambda *_: _STOP.__setitem__(0, True))
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    _set_pdeathsig(spec.get("parent_pid"))
    torch.set_num_threads(max(1, int(spec.get("threads", 1))))
    _STATUS["path"] = spec["status_path"]
    report(force=True, phase="inicio", task=spec["task"])
    code = 14
    try:
        if spec["task"] == "bench":
            for ds, p in spec["datasets"].items():
                bench_dataset(spec["root"], ds, p, spec["methods"][ds], spec["preset"], spec.get("extra"))
            code = 0
        else:
            report(force=True, phase="datos")
            data = Data(spec["data_path"])
            r = run_experiment(spec["method"], spec["dataset"], int(spec["seed"]), data, spec["root"], spec["preset"],
                               spec.get("extra"), concurrent=bool(spec.get("concurrent", True)))
            code = _EXIT.get(r, 14)
    except Interrupted:
        code = 12
    except torch.cuda.OutOfMemoryError:
        traceback.print_exc()
        code = 13
    except BaseException:  # noqa: BLE001
        traceback.print_exc()
        code = 14
    report(force=True, phase="fin", code=code)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


def _cpu_count():
    if os.environ.get("FLOWSEG_CPUS"):  # solo para pruebas
        return max(1, int(os.environ["FLOWSEG_CPUS"]))
    try:
        n = len(os.sched_getaffinity(0))
    except Exception:  # noqa: BLE001
        n = os.cpu_count() or 1
    try:  # límite del contenedor (cgroup v2), si lo hay
        with open("/sys/fs/cgroup/cpu.max") as f:
            q, per = f.read().split()[:2]
        if q != "max":
            n = min(n, max(1, int(int(q) / int(per))))
    except Exception:  # noqa: BLE001
        pass
    return max(1, n)


def _ram_avail_gb():
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 2 ** 20
    except Exception:  # noqa: BLE001
        pass
    return None


def gpu_query():
    """Uso de TODA la GPU: dict(util=% o None, used=MB, total=MB), o None si no hay forma de saberlo."""
    exe = os.environ.get("FLOWSEG_NVSMI") or shutil.which("nvidia-smi")
    if exe:
        try:
            r = subprocess.run([exe, "--query-gpu=utilization.gpu,memory.used,memory.total",
                                "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=15)
            u, used, tot = [float(x) for x in r.stdout.strip().splitlines()[0].split(",")[:3]]
            return dict(util=u, used=used, total=tot)
        except Exception:  # noqa: BLE001
            pass
    if DEV.type == "cuda":
        try:
            free, tot = torch.cuda.mem_get_info()
            return dict(util=None, used=(tot - free) / 2 ** 20, total=tot / 2 ** 20)
        except Exception:  # noqa: BLE001
            pass
    return None


# --- MPS (opcional): con él, los kernels chicos de varios procesos comparten la GPU al mismo tiempo en vez de
# turnarse. Se prueba antes de usarlo y, si algo falla, se sigue sin él.
_MPS = dict(on=False, started=False, exe=None, env={}, why="")
_MPS_TEST = r'''
import sys, time, torch
dev = "cuda" if torch.cuda.is_available() else "cpu"
x = torch.randn(16, 16, 64, 64, device=dev, requires_grad=True)
c = torch.nn.Conv2d(16, 16, 3, padding=1).to(dev)
for _ in range(5):
    c(x).square().mean().backward()
if dev == "cuda":
    torch.cuda.synchronize()
open(sys.argv[1], "w").write("ok")
time.sleep(float(sys.argv[2]))
'''


def _mps_control(cmd, env, timeout=20, wait=True):
    if not wait:
        try:
            p = subprocess.Popen([_MPS["exe"]], stdin=subprocess.PIPE, env=env, text=True,
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            p.stdin.write(cmd + "\n")
            p.stdin.close()
        except Exception:  # noqa: BLE001
            pass
        return ""
    try:
        return subprocess.run([_MPS["exe"]], input=cmd + "\n", env=env, capture_output=True, text=True,
                              timeout=timeout).stdout
    except Exception:  # noqa: BLE001
        return ""


def _mps_selftest(env, n=2, timeout=150):
    tdir = os.path.join(WORK_DIR, "mps", "test")
    shutil.rmtree(tdir, ignore_errors=True)
    os.makedirs(tdir, exist_ok=True)
    marks = [os.path.join(tdir, f"ok{i}") for i in range(n)]
    ps = [subprocess.Popen([sys.executable, "-c", _MPS_TEST, mk, "6"], env=env, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, text=True) for mk in marks]
    t_end = time.time() + timeout
    why = ""
    while time.time() < t_end:
        if all(os.path.exists(mk) for mk in marks):
            break
        dead = [p for p in ps if p.poll() is not None and p.returncode != 0]
        if dead:
            why = (dead[0].communicate()[0] or "").strip().splitlines()[-1:] or [f"código {dead[0].returncode}"]
            why = why[0][:200]
            break
        time.sleep(0.5)
    else:
        why = "la prueba no terminó a tiempo"
    servers = _mps_control("get_server_list", env) if not why else ""
    for p in ps:
        try:
            p.wait(timeout=30)
        except subprocess.TimeoutExpired:
            p.kill()
    if why:
        return False, why
    if not servers.strip():
        return False, "los procesos de prueba no pasaron por MPS"
    return True, ""


def mps_start(log=print):
    """Arranca MPS solo para los procesos de esta suite (carpeta de comunicación propia) y lo prueba."""
    exe = os.environ.get("FLOWSEG_MPS_CONTROL") or shutil.which("nvidia-cuda-mps-control")
    if not exe:
        _MPS["why"] = "esta máquina no trae MPS"
        return False
    base = os.path.join(WORK_DIR, "mps")
    env_mps = dict(CUDA_MPS_PIPE_DIRECTORY=os.path.join(base, "pipe"), CUDA_MPS_LOG_DIRECTORY=os.path.join(base, "log"))
    for d in env_mps.values():
        os.makedirs(d, exist_ok=True)
    _MPS.update(exe=exe, env=env_mps)
    try:
        r = subprocess.run([exe, "-d"], env=dict(os.environ, **env_mps), capture_output=True, text=True, timeout=30)
        if r.returncode != 0 and "already" in (r.stderr + r.stdout).lower():  # quedó uno de una corrida anterior
            _MPS["started"] = True
            mps_stop()
            _MPS.update(exe=exe, env=env_mps)
            r = subprocess.run([exe, "-d"], env=dict(os.environ, **env_mps), capture_output=True, text=True,
                               timeout=30)
    except Exception as e:  # noqa: BLE001
        _MPS["why"] = f"no arrancó ({e!r})"
        return False
    if r.returncode != 0:
        _MPS["why"] = f"no arrancó ({(r.stderr or r.stdout).strip()[:150]})"
        return False
    _MPS["started"] = True
    for alloc in (os.environ.get("PYTORCH_CUDA_ALLOC_CONF", ""), ""):  # con y sin segmentos expandibles
        env = dict(os.environ, **env_mps, PYTORCH_CUDA_ALLOC_CONF=alloc)
        ok, why = _mps_selftest(env)
        if ok:
            _MPS.update(on=True, env=dict(env_mps, PYTORCH_CUDA_ALLOC_CONF=alloc), why="")
            return True
        _MPS["why"] = f"la prueba falló ({why})"
        if not alloc:
            break
    mps_stop()
    return False


def mps_disable(why):
    """Los procesos nuevos ya no usan MPS (los que siguen corriendo con él terminan normalmente)."""
    if _MPS["on"]:
        _MPS.update(on=False, why=why)
        _mps_control("quit", dict(os.environ, **_MPS["env"]), wait=False)


def mps_stop():
    if not _MPS["started"]:
        return
    env = dict(os.environ, **_MPS["env"])
    _mps_control("quit", env, timeout=30)
    for name in ("nvidia-cuda-mps-control", "nvidia-cuda-mps-server"):
        try:
            pids = subprocess.run(["pgrep", "-x", name], capture_output=True, text=True, timeout=10).stdout.split()
        except Exception:  # noqa: BLE001
            pids = []
        for pid in pids:
            try:
                os.kill(int(pid), signal.SIGKILL)
            except Exception:  # noqa: BLE001
                pass
    _MPS.update(on=False, started=False)


class _Job:
    """Un experimento corriendo en su propio proceso."""

    def __init__(self, wid, key, proc, log_path, status_path, mps, need_mb, win=60.0):
        self.win = float(win)
        self.wid, self.key, self.proc, self.log_path, self.status_path = wid, key, proc, log_path, status_path
        self.mps, self.need_mb, self.t0, self.st, self.rate, self.samples = mps, need_mb, time.time(), {}, None, []
        self.t_status = time.time()
        self.term_t, self.watchdog = None, False

    def read(self):
        try:
            with open(self.status_path) as f:
                st = json.load(f)
        except Exception:  # noqa: BLE001
            return self.st
        new = st.get("t") != self.st.get("t")
        if new:
            self.t_status = time.time()
        self.st = st
        if not new:
            return st
        if st.get("phase") == "train" and isinstance(st.get("it"), int):
            self.samples.append((float(st["t"]), int(st["it"])))
            self.samples = [x for x in self.samples if x[0] > float(st["t"]) - self.win][-60:]
            if len(self.samples) >= 2 and self.samples[-1][0] - self.samples[0][0] >= min(20.0, self.win / 2):
                (ta, ia), (tb, ib) = self.samples[0], self.samples[-1]
                if ib >= ia:
                    self.rate = (ib - ia) / max(tb - ta, 1e-6)
        else:
            self.samples = []
        return st

    def warm(self, warm_s=40.0):
        return self.st.get("phase") not in (None, "inicio", "datos") and time.time() - self.t0 > warm_s

    def tail(self, n=12):
        try:
            with open(self.log_path, errors="replace") as f:
                return "".join(f.readlines()[-n:])
        except Exception:  # noqa: BLE001
            return ""


def _spawn(wid, task, spec, env_extra):
    os.makedirs(WORK_DIR, exist_ok=True)
    lib_dir = os.path.dirname(os.path.abspath(__file__))
    status_path = os.path.join(WORK_DIR, f"w{wid}.status.json")
    spec = dict(spec, task=task, status_path=status_path, parent_pid=os.getpid())
    spec_path = os.path.join(WORK_DIR, f"w{wid}.spec.json")
    _atomic_json(spec, spec_path)
    try:
        os.remove(status_path)
    except FileNotFoundError:
        pass
    log_path = os.path.join(WORK_DIR, f"w{wid}.log")
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONUNBUFFERED="1", **env_extra)
    code = f"import sys; sys.path.insert(0, {lib_dir!r}); import flowseg; flowseg.worker_main({spec_path!r})"
    with open(log_path, "w") as lf:
        proc = subprocess.Popen([sys.executable, "-u", "-c", code], stdout=lf, stderr=subprocess.STDOUT, env=env,
                                cwd=WORK_DIR, start_new_session=True)
    return proc, log_path, status_path


class _Screen:
    """Un bloque de estado que se actualiza en su lugar (en Colab/Jupyter) o se imprime cada tanto (en terminal)."""

    def __init__(self, ui=True):
        self.h, self.last_txt, self.t_last = None, None, 0.0
        if ui:
            try:
                from IPython import get_ipython
                if get_ipython() is not None:
                    from IPython.display import HTML, display
                    self.HTML = HTML
                    self.h = display(HTML("<pre>iniciando…</pre>"), display_id=True)
            except Exception:  # noqa: BLE001
                self.h = None

    def show(self, txt, force=False):
        if self.h is not None:
            try:
                import html as _html
                self.h.update(self.HTML("<pre style='font-size:12.5px;line-height:1.4'>" + _html.escape(txt) +
                                        "</pre>"))
                return
            except Exception:  # noqa: BLE001
                pass
        if txt != self.last_txt and (force or time.time() - self.t_last >= 120):
            print(txt, flush=True)
            self.last_txt, self.t_last = txt, time.time()


def _hms(sec):
    sec = max(0, int(sec))
    return f"{sec // 3600}:{sec % 3600 // 60:02d}" if sec >= 3600 else f"{sec // 60} min"


def _need_default_mb(ds, m, observed):
    """Memoria esperada (MB) para un experimento sin medición propia: lo visto en esta sesión, escalado por método."""
    if (ds, m) in observed:
        return observed[(ds, m)]
    same_ds = [v for (d, _), v in observed.items() if d == ds]
    base = max(same_ds) if same_ds else (max(observed.values()) if observed else 6000.0)
    return base * (2.0 if m == "prob_unet" else 1.0)


def run_parallel(queue, root, data_paths, preset="paper", max_hours=None, extra=None, workers="auto", mps="auto",
                 bench="auto", ui=True, poll_s=5.0, show_every=20.0, util_target=92.0, ramp_s=45.0, warm_s=40.0,
                 settle_s=10.0, rate_win=60.0):
    """Corre la cola con VARIOS experimentos a la vez en la misma GPU, cada uno en su propio proceso.

    workers: "auto" (agrega procesos mientras la GPU tenga tiempo libre y memoria, y haya CPU y RAM) o un número
    máximo. mps: "auto" | True | False. bench: "auto" | True | False (medir costos aislados en esta GPU).
    Salta lo terminado, reanuda lo interrumpido y respeta los candados de otras sesiones de Colab."""
    t_start = time.time()
    extra = extra or {}
    os.makedirs(WORK_DIR, exist_ok=True)
    queue = [(ds, m, int(s)) for ds, m, s in queue]
    missing = sorted({ds for ds, _, _ in queue if ds not in data_paths})
    for ds in missing:
        print(f"(sin datos para '{ds}': se saltan sus experimentos)")
    queue = [q for q in queue if q[0] in data_paths]
    # Orden: semilla por semilla (núcleo antes que ablaciones) y, dentro de cada una, primero los más largos, para
    # que al final no quede un solo experimento largo ocupando la GPU.
    pos = {q: i for i, q in enumerate(queue)}
    trained0 = {q: is_trained(root, q[0], q[1], q[2], preset, extra) for q in queue}  # solo les falta evaluar

    def dur(q):
        ds, m, _ = q
        return _MIN_PRIOR.get(ds, 15) * _METHOD_FACTOR.get(m, 1.0) * (0.1 if trained0.get(q) else 1.0)

    def late(q):  # ablaciones y el control de presupuesto doble van al final
        return q[1] in ABLATIONS or q[1] in BUDGET_METHODS

    queue.sort(key=lambda q: (late(q), q[2], -dur(q), pos[q]))
    cuda = DEV.type == "cuda"
    gpu_info = cuda or bool(os.environ.get("FLOWSEG_NVSMI"))  # (la variable solo se usa en pruebas sin GPU)
    gname, gmem = gpu_name(), gpu_mem_gb()
    ncpu = _cpu_count()
    cap_cpu = ncpu - 1 if ncpu >= 4 else ncpu
    cap_user = None if str(workers).strip().lower() in ("auto", "", "none", "0") else max(1, int(workers))
    cap = min(16, cap_cpu, cap_user or 16)
    rate_u = colab_rate(gname, gmem) if cuda else None
    print(f"GPU: {gname}" + (f" ({gmem:.0f} GB)" if cuda else "") + f" · {ncpu} CPU · RAM libre "
          f"{(_ram_avail_gb() or 0):.0f} GB · hasta {cap} experimento(s) a la vez", flush=True)

    def state(q):
        return run_state(root, q[0], q[1], q[2], preset, extra)[0]

    pending = [q for q in queue if state(q) != "hecho"]
    if not pending:
        print("No hay nada pendiente en la cola.")
    # --- 1) costos aislados en esta GPU (antes de lanzar a nadie)
    do_bench = bench is True or (bench == "auto" and cuda and gmem >= 20)
    want = {}
    for ds, m, _ in queue:
        want.setdefault(ds, [])
        if m not in want[ds]:
            want[ds].append(m)

    def bench_missing():
        out = {}
        for ds, ms in want.items():
            try:
                with open(bench_file(root, ds)) as f:
                    have = json.load(f).get("methods", {}) or {}
            except Exception:  # noqa: BLE001
                have = {}
            miss = []
            for m in ms:
                if m not in have:
                    miss.append(m)
                    continue
                hv = have[m].get("variants") or {}
                if any(m + v["tag"] not in hv for v in eval_variants(make_cfg(m, ds, 0, preset, extra))):
                    miss.append(m)  # ya medido, pero le falta una variante nueva (solo se mide esa)
            if miss:
                out[ds] = miss
        return out

    def run_bench(miss):
        n = sum(len(v) for v in miss.values())
        print(f"Midiendo costos (latencia, it/s, memoria) en esta GPU sin nada más corriendo: {n} método(s), unos "
              "minutos, una sola vez por tipo de GPU…", flush=True)
        job_proc, log_path, st_path = _spawn("bench", "bench", dict(
            root=root, datasets={ds: data_paths[ds] for ds in miss}, methods=miss, preset=preset, extra=extra), {})
        job = _Job("bench", ("costos", "", 0), job_proc, log_path, st_path, False, 0)
        shown = 0

        def show_new():  # va mostrando cada método medido
            nonlocal shown
            lines = [l for l in job.tail(10 ** 6).splitlines() if l.startswith("[costos")]
            for l in lines[shown:]:
                print("  " + l, flush=True)
            shown = len(lines)

        try:
            while job.proc.poll() is None:
                time.sleep(2)
                show_new()
        except KeyboardInterrupt:
            job.proc.terminate()
            job.proc.wait()
            raise
        show_new()
        if job.proc.returncode != 0:
            print("⚠️ No se pudieron medir los costos (se sigue igual; se reintenta la próxima vez):\n" + job.tail(8))

    if do_bench and pending:
        miss = bench_missing()
        if miss:
            try:
                run_bench(miss)
            except KeyboardInterrupt:
                print("Detenido.")
                return
    bench_now = {ds: (b.get("methods", {}) if isinstance(b, dict) else {})
                 for ds, b in load_bench(root).get(gpu_tag(gname, gmem), {}).items()}
    # --- 2) MPS (solo GPUs grandes, donde un solo proceso no la llena)
    use_mps = bool(pending) and (mps is True or (mps == "auto" and cuda and gmem >= 30 and cap >= 3))
    if use_mps:
        if mps_start():
            print("MPS activado: los experimentos comparten la GPU al mismo tiempo.", flush=True)
        else:
            print(f"(MPS no disponible: {_MPS['why']}; los experimentos se turnan la GPU)", flush=True)
    # --- 3) bucle principal
    scr = _Screen(ui)
    active, done_now, failed, cool, tries = [], [], {}, {}, {}
    observed = {}  # memoria máxima vista por (dataset, método), MB
    util_hist = []
    target, wid, last_spawn, hold_until, warm_t = 1, 0, 0.0, 0.0, None
    speed_hist, plateau = {}, None  # rendimiento relativo medido con n procesos; tope si agregar uno no ayudó
    stop_spawn, t_show, t_recheck = False, 0.0, 0.0
    others_wait_msg = 0.0
    events = []

    def ev(msg):
        line = time.strftime("%H:%M ") + msg
        events.append(line)
        print(line, flush=True)

    def solo_its(q):
        b = bench_now.get(q[0], {}).get(q[1])
        return (b or {}).get("train", {}).get("it_per_s")

    def need_mb(q):
        b = bench_now.get(q[0], {}).get(q[1])
        if b and b.get("train", {}).get("reserved_mb"):
            return max(b["train"]["reserved_mb"], b.get("infer_reserved_mb", 0.0)) * 1.1 + 700
        return _need_default_mb(q[0], q[1], observed) * 1.1 + 700

    def iters_of(q):
        return int(make_cfg(q[1], q[0], q[2], preset, extra)["iters"])

    def speed_now():
        """Cuántas "GPUs de un experimento" rinde ahora: suma de (ritmo real / ritmo aislado medido en esta GPU)."""
        tr = [j for j in active if j.rate and solo_its(j.key) and j.st.get("phase") == "train"]
        if not tr:
            return None
        sp = sum(j.rate / solo_its(j.key) for j in tr)
        working = [j for j in active if j.st.get("phase") in ("train", "val", "val_k", "val_T", "eval")]
        return sp * max(1, len(working)) / len(tr)  # los que validan o evalúan también avanzan

    def eta_text():
        """Tiempo que falta usando el ritmo real de los procesos y la velocidad aislada medida en esta GPU."""
        speed = speed_now()
        if not speed:
            return ""
        left = 0.0
        for q in pending:
            its = solo_its(q)
            if not its:
                return f"rinde ≈ ×{speed:.1f} vs. uno a la vez"
            # entrenamiento + validaciones + evaluación final (aprox.); si ya está entrenado, solo la evaluación
            left += iters_of(q) / its * (0.15 if trained0.get(q) else 1.25)
        for j in active:
            its = solo_its(j.key)
            if its:
                n = iters_of(j.key)
                it_now = int(j.st.get("it") or 0) if j.st.get("phase") in ("train", "val") else n
                left += max(0, n - it_now) / its * 1.15 + 0.1 * n / its
        h = left / max(speed, 1e-6) / 3600
        u = f" (≈ {h * rate_u:.0f} unidades de Colab)" if rate_u else ""
        return f"rinde ≈ ×{speed:.1f} vs. uno a la vez · faltan ≈ {h:.1f} h{u}"

    def screen():
        g = gpu_query() if gpu_info else None
        ram = _ram_avail_gb()
        head = [f"⏱ {_hms(time.time() - t_start)} · {len(active)} en paralelo"
                + (f" · GPU {g['util']:.0f}%" if g and g.get("util") is not None else "")
                + (f" · memoria GPU {g['used'] / 1024:.0f}/{g['total'] / 1024:.0f} GB" if g else "")
                + (f" · RAM libre {ram:.0f} GB" if ram is not None else "")
                + (" · MPS" if _MPS["on"] else ""),
                f"   terminados en esta sesión: {len(done_now)} · faltan {len(pending) + len(active)}"
                + (f" · {eta}" if (eta := eta_text()) else "")]
        rows = []
        for j in sorted(active, key=lambda x: x.wid):
            ds, m, s = j.key
            st = j.st
            ph = st.get("phase")
            if ph == "train":
                it, its = int(st.get("it") or 0), int(st.get("iters") or 1)
                r = f"{j.rate:.1f} it/s" if j.rate else "…"
                left = f" · ~{_hms((its - it) / j.rate)}" if j.rate else ""
                txt = f"entrenando {it}/{its} ({100 * it / max(its, 1):.0f}%) · {r}{left}"
                if int(st.get("micro") or 1) > 1:
                    txt += f" · lote en {st['micro']} partes"
            elif ph == "val":
                txt = f"validando (it {st.get('it')})"
            elif ph == "val_k":
                txt = "eligiendo subpasos en validación"
            elif ph == "val_T":
                txt = "eligiendo T en validación"
            elif ph == "eval":
                txt = (f"evaluando {st.get('variant', '')} ({st.get('i_var', '?')}/{st.get('n_var', '?')})"
                       + (f" · {st.get('ev_done', 0)}/{st.get('ev_total')} imágenes" if st.get("ev_total") else ""))
            elif ph == "datos":
                txt = "cargando datos"
            else:
                txt = "arrancando"
            mem = f" · {st['mem_mb'] / 1024:.1f} GB" if st.get("mem_mb") else ""
            rows.append(f"   {ds:9s} {m:15s} s{s}  {txt}{mem}")
        return "\n".join(head + rows)

    def spawn(q):
        nonlocal wid, last_spawn
        wid += 1
        env = dict(_MPS["env"]) if _MPS["on"] else {}
        spec = dict(root=root, dataset=q[0], method=q[1], seed=q[2], preset=preset, extra=extra,
                    data_path=data_paths[q[0]], concurrent=True)
        proc, lp, sp = _spawn(wid, "run", spec, env)
        active.append(_Job(wid, q, proc, lp, sp, _MPS["on"], need_mb(q), rate_win))
        last_spawn = time.time()
        pending.remove(q)
        ds, m, s = q
        ev(f"▶ {ds}/{m}_s{s} ({len(active)} en paralelo)")

    def finish(j):
        nonlocal target, hold_until
        active.remove(j)
        st = j.read()
        rc = j.proc.returncode
        mx = st.get("max_mem_mb")
        if mx:
            observed[(j.key[0], j.key[1])] = max(observed.get((j.key[0], j.key[1]), 0.0), float(mx))
        ds, m, s = j.key
        name = f"{ds}/{m}_s{s}"
        if rc == 0:
            done_now.append(j.key)
            res = os.path.join(root, "runs", ds, f"{m}_s{s}", "results.json")
            info = ""
            try:
                with open(res) as f:
                    r = json.load(f)
                Sl = sorted(r.get("S_list") or [16])
                info = f" · GED({Sl[-1]}) {r.get(f'ged{Sl[-1]}', float('nan')):.4f} · Dice {r.get('dice_fssn', float('nan')):.3f}"
            except Exception:  # noqa: BLE001
                pass
            if trained0.get(j.key):
                ev(f"✅ {name}: variantes nuevas evaluadas (sin reentrenar) en {_hms(time.time() - j.t0)}")
            else:
                ev(f"✅ {name} terminado en {_hms(time.time() - j.t0)}{info}")
        elif rc == 10:
            cool[j.key] = time.time() + 120
            pending.append(j.key)
        elif rc == 12:
            if j.watchdog:
                tries[j.key] = tries.get(j.key, 0) + 1
                if j.mps and _MPS["on"]:
                    mps_disable("un proceso con MPS se quedó sin avanzar")
                    ev("⚠️ desactivo MPS para los procesos nuevos (por precaución)")
                if tries[j.key] > 2:
                    failed[j.key] = "sin avanzar"
                    ev(f"❌ {name}: se quedó sin avanzar varias veces (se reintenta en la próxima corrida)")
            pending.append(j.key)
        elif rc == 13:
            tries[j.key] = tries.get(j.key, 0) + 1
            target = max(1, len(active))
            hold_until = time.time() + 180
            if tries[j.key] <= 3:
                cool[j.key] = time.time() + 120
                pending.append(j.key)
                ev(f"⚠️ {name}: sin memoria en la GPU con {len(active) + 1} a la vez; se reintenta con menos procesos")
            else:
                failed[j.key] = "sin memoria"
                ev(f"❌ {name}: no cupo en la memoria de la GPU (se reintenta en la próxima corrida)")
        elif rc == 11:
            failed[j.key] = "error"
            ev(f"❌ {name}: error (detalle en runs/{ds}/{m}_s{s}/error.txt); se reintenta en la próxima corrida")
        else:
            tries[j.key] = tries.get(j.key, 0) + 1
            killed = rc is not None and rc < 0
            if j.mps and _MPS["on"]:
                mps_disable(f"un proceso con MPS terminó mal (código {rc})")
                ev("⚠️ desactivo MPS para los procesos nuevos (por precaución)")
            if killed and rc == -signal.SIGKILL:
                target = max(1, len(active))
                hold_until = time.time() + 180
            if tries[j.key] <= 2:
                cool[j.key] = time.time() + 60
                pending.append(j.key)
                ev(f"⚠️ {name}: el proceso terminó mal (código {rc}); se reintenta. Últimas líneas:\n{j.tail(8)}")
            else:
                failed[j.key] = f"código {rc}"
                ev(f"❌ {name}: falló varias veces (código {rc}). Últimas líneas:\n{j.tail(12)}")
        pending.sort(key=lambda q: (late(q), q[2], -dur(q), pos[q]))

    def runnable():
        now = time.time()
        out = []
        for q in pending:
            if cool.get(q, 0) > now or q in failed:
                continue
            out.append(q)
        return out

    try:
        while True:
            now = time.time()
            for j in list(active):
                st = j.read()
                if st.get("max_mem_mb"):
                    k2 = (j.key[0], j.key[1])
                    observed[k2] = max(observed.get(k2, 0.0), float(st["max_mem_mb"]))
                if j.proc.poll() is not None:
                    finish(j)
                elif j.term_t is None and (now - j.t_status > 20 * 60 or (not j.st and now - j.t0 > 300)):
                    # sin señales de vida (o ni siquiera arrancó en 5 min): se reinicia
                    ev(f"⚠️ {j.key[0]}/{j.key[1]}_s{j.key[2]} no avanza; lo reinicio")
                    j.proc.terminate()
                    j.term_t, j.watchdog = now, True
                elif j.term_t is not None and now - j.term_t > 90:
                    j.proc.kill()
            # muestras de uso de la GPU para decidir si cabe uno más
            g = gpu_query() if gpu_info else None
            if g and g.get("util") is not None:
                util_hist.append((now, g["util"]))
                util_hist = [x for x in util_hist if x[0] > now - 120]
            if now - t_recheck > 60:  # ¿alguna otra sesión soltó o terminó algo?
                t_recheck = now
                for q in list(pending):
                    stq = state(q)
                    if stq == "hecho":
                        pending.remove(q)
                    elif stq == "otra sesión":
                        cool[q] = now + 60
            if max_hours and not stop_spawn and (now - t_start) / 3600 > max_hours:
                stop_spawn = True
                ev(f"⏹ se alcanzó el límite de {max_hours} h: no empiezo más; espero a los {len(active)} en curso")
            # ¿lanzar otro?
            cand = runnable() if not stop_spawn else []
            warm = all(j.warm(warm_s) for j in active)
            if warm and warm_t is None:
                warm_t = now
            elif not warm:
                warm_t = None
            if warm_t is not None and now > warm_t + settle_s + rate_win and active:  # ritmos ya sin mezcla
                sp = speed_now()
                if sp:
                    h_n = speed_hist.setdefault(len(active), [])
                    h_n.append((now, sp))
                    speed_hist[len(active)] = [x for x in h_n if x[0] > now - 1800][-400:]
            if cand:
                q = cand[0]
                recent = [u for t, u in util_hist if warm_t is not None and t > max(now - 60, warm_t + settle_s)]
                util = sum(recent) / len(recent) if len(recent) >= 4 else None
                ram = _ram_avail_gb()
                free = (g["total"] - g["used"]) if g else None
                reserve = 1024 + 0.04 * (g["total"] if g else 0)
                # lo que todavía van a pedir los que recién arrancan (su memoria aún no aparece como usada)
                coming = sum(max(0.0, j.need_mb - float(j.st.get("mem_mb") or 0.0) - 700) for j in active
                             if not j.warm(warm_s))
                fits = free is None or not active or free - coming >= need_mb(q) + reserve
                busy_micro = any(int(j.st.get("micro") or 1) > 1 for j in active)
                ok = (len(active) < cap and (ram is None or ram >= 3.0 or not active) and fits and not busy_micro)
                if ok and active:
                    if len(active) < target:  # se liberó un lugar que ya sabíamos que se aprovecha
                        ok = True
                    else:  # subir uno más: solo si la GPU todavía tiene tiempo libre (medido con todos ya andando)
                        have_util = g is not None and g.get("util") is not None
                        ok = (now >= hold_until and (warm or now - last_spawn > 240) and now - last_spawn >= ramp_s
                              and (_MPS["on"] or not have_util or (util is not None and util < util_target)))
                        # ...y, si se puede medir (hay costos aislados de esta GPU), solo después de ver cuánto rinde
                        # con los que ya hay, y solo si el último que se agregó de verdad aumentó el rendimiento total
                        n = len(active)
                        cur = [v for t, v in speed_hist.get(n, []) if t > now - 180]
                        prev = [v for t, v in speed_hist.get(n - 1, [])]
                        measurable = any(solo_its(j.key) for j in active)
                        if ok and plateau is not None and n + 1 >= plateau[0] and now < plateau[1]:
                            ok = False  # ya se vio que con n+1 no rinde más (se vuelve a probar en 30 min)
                        elif ok and measurable:
                            if len(cur) < 6:
                                ok = False  # todavía midiendo cuánto rinde con n
                            elif len(prev) >= 6 and np.mean(cur) < 1.05 * np.mean(prev[-36:]):
                                ok = False
                                plateau = (n, now + 1800)
                                target = max(1, n - 1)  # el último no ayudó: al terminar uno, no se reemplaza
                                ev(f"ℹ️ con {n} a la vez rinde ×{np.mean(cur):.1f} y con {n - 1} rendía "
                                   f"×{np.mean(prev[-36:]):.1f}: me quedo con {n - 1} a la vez")
                if ok:
                    if active and len(active) >= target:
                        target = len(active) + 1
                    spawn(q)
            if not active:
                if stop_spawn or not pending or all(q in failed for q in pending):
                    break
                if not runnable() and now - others_wait_msg > 600:  # lo que queda lo tiene otra sesión (o espera)
                    others_wait_msg = now
                    held = [q for q in pending if q not in failed]
                    ev(f"Quedan {len(held)} experimentos tomados por otra sesión o en espera; reviso cada minuto "
                       f"(si esa sesión se cortó, se retoman solos a los ~{LOCK_STALE_S // 60} min)")
            if now - t_show >= show_every:
                t_show = now
                scr.show(screen())
            time.sleep(poll_s)
    except KeyboardInterrupt:
        print("\nDeteniendo: cada experimento guarda su checkpoint (puede tardar hasta un minuto)…", flush=True)
        for j in active:
            try:
                j.proc.send_signal(signal.SIGTERM)
            except Exception:  # noqa: BLE001
                pass
        try:
            t_end = time.time() + 150
            while any(j.proc.poll() is None for j in active) and time.time() < t_end:
                time.sleep(1)
        except KeyboardInterrupt:
            pass
        for j in active:
            if j.proc.poll() is None:
                j.proc.kill()
        print("Detenido. Vuelve a correr esta celda para seguir donde quedó.", flush=True)
        return
    finally:
        mps_stop()
    scr.show(screen(), force=True)
    print(f"Listo por ahora: {len(done_now)} terminados en esta sesión ({_hms(time.time() - t_start)})."
          + (f" Con problemas (se reintentan la próxima vez): {', '.join(f'{d}/{m}_s{s}' for d, m, s in failed)}"
             if failed else ""), flush=True)
    # costos aislados al final si en esta GPU no se midieron antes y no hay medición de ninguna GPU
    if bench == "auto" and cuda and not do_bench and not stop_spawn:
        have_any = load_bench(root)
        miss = {ds: ms for ds, ms in bench_missing().items()
                if not any(ds in v for v in have_any.values())}
        if miss and not any(state(q) != "hecho" for q in queue):
            try:
                run_bench(miss)
            except KeyboardInterrupt:
                print("Detenido.")


# ============================================================================ análisis: tablas, estadística, figuras
REF = "cam_dec"  # nuestro método principal: todas las comparaciones pareadas son contra él
LABELS = {
    "cam_dec": "Caminito (nuestro): decoder", "cam_dec_k2": "Caminito, 2 subpasos por cabeza",
    "cam_dec_k4": "Caminito, 4 subpasos por cabeza", "cam_dec_local": "Caminito, entrenamiento local",
    "cam_dec_local_k2": "Caminito local, 2 subpasos", "cam_dec_local_k4": "Caminito local, 4 subpasos",
    "fm": "FM estándar (U-Net iterada, T=8)", "fm_T1": "FM estándar, T=1", "fm_T2": "FM estándar, T=2",
    "fm_T4": "FM estándar, T=4", "fm_T16": "FM estándar, T=16",
    "flowssn": "Flow-SSN (T=50)", "flowssn_T10": "Flow-SSN (T=10)", "ssn": "SSN (rango 10)",
    "prob_unet": "Prob. U-Net", "unet": "U-Net determinista",
    "cam_late": "Caminito: encoder tardío + decoder", "cam_junction": "Caminito: uniones skip+decoder",
    "cam_encdec": "Caminito: encoder + decoder", "cam_enc": "Caminito: solo encoder",
    "cam_dec_ch16": "Caminito: cabezas de 16 canales", "cam_dec_ch64": "Caminito: cabezas de 64 canales",
    "cam_dec_fine": "Caminito: una cabeza por bloque",
    "cam_dec_k8": "Caminito, 8 subpasos por cabeza", "cam_dec_local_k8": "Caminito local, 8 subpasos",
    "cam_d0_shared": "Control: UNA cabeza compartida sobre d0 (tipo DDP)",
    "cam_d0x4": "Control: 4 cabezas por tramo, todas sobre d0",
    "cam_dec_rev": "Control: mismos sitios en orden inverso (fino→grueso)",
}
PAPER_NAMES = {
    "cam_dec": "Ours (decoder heads)", "cam_dec_k2": "Ours, 2 sub-steps/head", "cam_dec_k4": "Ours, 4 sub-steps/head",
    "cam_dec_local": "Ours, local training", "fm": "Flow matching (T=8)", "fm_T1": "Flow matching (T=1)",
    "fm_T2": "Flow matching (T=2)", "fm_T4": "Flow matching (T=4)", "fm_T16": "Flow matching (T=16)",
    "flowssn": "Flow-SSN (T=50)", "flowssn_T10": "Flow-SSN (T=10)", "ssn": "SSN", "prob_unet": "Prob. U-Net",
    "unet": "U-Net (deterministic)", "cam_late": "Ours: late enc.+dec.", "cam_junction": "Ours: junctions",
    "cam_encdec": "Ours: enc.+dec.", "cam_enc": "Ours: encoder only", "cam_dec_ch16": "Ours: 16-ch heads",
    "cam_dec_ch64": "Ours: 64-ch heads", "cam_dec_fine": "Ours: one head per block",
    "cam_dec_k8": "Ours, 8 sub-steps/head", "cam_d0_shared": "Single shared head on final features (DDP-like)",
    "cam_d0x4": "Time-specific heads, all on final features", "cam_dec_rev": "Ours, reversed site order",
}
MAIN_ORDER = ["unet", "prob_unet", "ssn", "flowssn_T10", "flowssn", "fm_T1", "fm_T2", "fm_T4", "fm", "fm_T16",
              "cam_dec", "cam_dec_k2", "cam_dec_k4", "cam_dec_k8", "cam_dec_local"]
ABL_ORDER = ["cam_dec", "cam_dec_fine", "cam_late", "cam_junction", "cam_encdec", "cam_enc", "cam_dec_ch16",
             "cam_dec_ch64", "cam_dec_local"]
DS_NAMES = {"lidc": "LIDC-IDRI", "lidc_hpu": "LIDC-IDRI (recortes HPU)", "refuge": "REFUGE-MultiRater",
            "ima": "IMA++ (ISIC)", "synth": "Sintético"}
TEST_METRICS = ["ged100", "ged16", "hm_rect100", "hm_rep16", "dice_fssn", "dice_exp", "ncc", "brier", "soft_dice"]
NONINF_MARGIN = 0.01  # margen de no inferioridad en GED (1 centésima)
NONINF_STRICT = (0.005, 0.003)  # márgenes más estrictos que se reportan como análisis de sensibilidad
EQUIV_MARGIN = 0.005  # controles del mecanismo: |ΔGED(100)| < 0.005 (IC completo) = "misma calidad" (fijado de antemano)
MECH_COMPARE = MECH_METHODS + ["cam_dec_ch16"]  # se comparan contra el caminito con el MISMO k

LITERATURE_MD = """### Resultados publicados (referencia, NO re-corridos aquí)

**LIDC-IDRI 128×128** (tabla 1 y tabla 7 de Flow-SSN, ICCV 2025; los valores de otros métodos vienen de sus artículos):

| Método | GED (16) ↓ | GED (≤100) ↓ | HM-IoU ↑ | Dice ↑ | Parámetros |
|---|---|---|---|---|---|
| U-Net | – | 0.676 | 0.463 | 0.519 | 9M |
| Prob. U-Net | 0.287 | 0.252 | 0.500 | 0.390 | 18M |
| PHiSeg | – | 0.225 | 0.595 | 0.486 | 63M |
| SSN | – | 0.225 | 0.555 | 0.436 | 41M |
| cFlow | – | 0.225 | 0.584 | 0.449 | – |
| CIMD (difusión) | 0.234 | – | 0.587 | – | 24M |
| CCDM (difusión categórica, 250 pasos) | 0.212 | 0.183† | 0.623 | – | 9M |
| P²SAM | 0.218 | 0.216 | 0.679 | – | – |
| MoSE | 0.218 | 0.189 | 0.624 | – | 42M |
| JProbUNet | – | 0.206 | 0.647 | 0.511 | – |
| GMM_NF (VAE con mezcla gaussiana + flujo normalizante)† | 0.196 | 0.184 | 0.641 | – | – |
| Flow-SSN continuo (Euler, T=50) | 0.210 | 0.182 | 0.873* | 0.611 | 14M |
| Flow-SSN continuo (Euler, T=250) | 0.207 | 0.181 | 0.873* | 0.611 | 14M |
| NADS (preprint, jun. 2026, sin revisión por pares) | 0.172 | 0.164 | 0.658 | – | 26M activos |

\\* El HM-IoU de Flow-SSN empareja 100 muestras con 4 anotadores (rectangular) y por eso es mucho más alto; aquí
se reporta como `HM-IoU (100, rectangular)`. El de los demás replica las anotaciones (`HM-IoU (16, replicado)`).
Los splits publicados varían entre artículos (PHiSeg no fijó semilla); por eso la comparación **justa** es la de
nuestras tablas, donde todos los métodos se entrenan y evalúan igual.

† Según la tabla 1 de NADS (arXiv 2606.21061), que toma esos valores del artículo de GMM_NF y sigue su protocolo;
verifícalos en los artículos originales antes de citarlos. NADS reporta 3 semillas y su "26M" son los parámetros
activos de la subred muestreada (la superred guarda 387M).

**REFUGE-MultiRater 256×256** (Flow-SSN, tabla 2 y fig. 9): Flow-SSN continuo GED 0.112 (16 muestras) y 0.089
(100), HM-IoU 0.751 / 0.832, Dice 0.869; Flow-SSN discreto (IAF) GED 0.116 / 0.089 / 0.081 (16/100/512 muestras),
Dice 0.872. Dice de otros (Zhu et al.): U-Net 0.689, TransUNet 0.808, Prob. U-Net 0.689, MRNet 0.806, SAM 0.826,
MedSAM 0.821, MSA 0.831, SPA 0.854. Su recorte y resolución difieren de los nuestros (aquí 128×128 centrado en el disco).

**IMA++**: es un dataset nuevo (2025) sin resultados publicados de segmentación estocástica: los de este estudio
serían los primeros.

Costo publicado (Flow-SSN, tabla 6, "FLOPS" por muestra): Flow-SSN 51 G (T=50) y 207 G (T=250); CCDM 365 G
(50 pasos) y 1.83 T (250 pasos). Aquí reportamos MACs (1 MAC = 2 FLOPs). Medidos con el código oficial de Flow-SSN
(commit 2ee24fe; detalle en `costo_flowssn.md`), sus 51 G y 207 G coinciden con MACs, no con FLOPs: se comparan
directamente con nuestros GMACs. La unidad de los de CCDM (tomados de su figura 5) no está verificada.
"""


DS_ORDER = ["lidc", "lidc_hpu", "refuge", "ima", "synth"]


def _ds_sorted(names):
    return sorted(names, key=lambda d: (DS_ORDER.index(d) if d in DS_ORDER else 99, d))


def _split_k(cfg_name):
    """'cam_d0x4_k4' -> ('cam_d0x4', 4); 'cam_dec' -> ('cam_dec', 1)."""
    m = re.match(r"^(.*)_k(\d+)$", cfg_name)
    return (m.group(1), int(m.group(2))) if m else (cfg_name, 1)


def _cfg_k(method, k):
    return method if int(k) == 1 else f"{method}_k{int(k)}"


def label(cfg_name, T=None):
    """Nombre legible; para FM y Flow-SSN usa el número real de pasos si se conoce."""
    if "_2x" in cfg_name:  # control de convergencia
        return label(cfg_name.replace("_2x", ""), T) + " · 2× iteraciones"
    if T and cfg_name.startswith("fm"):
        return "FM estándar (U-Net iterada, T=8)" if cfg_name == "fm" and int(T) == 8 else f"FM estándar, T={int(T)}"
    if T and cfg_name.startswith("flowssn"):
        return f"Flow-SSN (T={int(T)})"
    if cfg_name in LABELS:
        return LABELS[cfg_name]
    base, k = _split_k(cfg_name)
    if k > 1 and base in LABELS:
        return f"{LABELS[base]}, {k} subpasos por cabeza"
    return cfg_name


def paper_name(cfg_name):
    if "_2x" in cfg_name:
        return paper_name(cfg_name.replace("_2x", "")) + " (2× iterations)"
    if cfg_name in PAPER_NAMES:
        return PAPER_NAMES[cfg_name]
    base, k = _split_k(cfg_name)
    if k > 1 and base in PAPER_NAMES:
        return f"{PAPER_NAMES[base]}, {k} sub-steps/head"
    return cfg_name


def _lab(a):
    return label(a["config"], a.get("T"))


def collect(root, isolated_costs=True, datasets=None):
    """Una fila por (corrida, variante). isolated_costs=True: latencia, it/s y memoria salen del banco de costos
    aislado (una sola GPU para todos los métodos) cuando existe; si no, de cada corrida. datasets (v2.5.1): solo
    esos datasets (None = todos)."""
    rows = []
    pats = [os.path.join(root, "runs", d, "*", "results*.json") for d in datasets] if datasets else [
        os.path.join(root, "runs", "*", "*", "results*.json")]
    for p in sorted(q for pat in pats for q in glob.glob(pat)):
        try:
            with open(p) as f:
                r = json.load(f)
        except Exception:  # noqa: BLE001
            continue
        mem = r.get("train_mem") or {}
        row = dict(dataset=r["dataset"], method=r["method"], tag=r.get("tag", ""), config=r["config"],
                   seed=int(r["seed"]), path=os.path.dirname(p), T=r.get("T"), k=r.get("k"),
                   S_list=r.get("S_list"), params=r.get("params"), macs_first=r.get("macs_first"),
                   macs_extra=r.get("macs_extra"), train_min=r.get("train_minutes"), eval_min=r.get("eval_minutes"),
                   it_per_s=r.get("it_per_s"), peak_mb=mem.get("peak_mb"), act_mb=mem.get("act_mb"),
                   best_it=r.get("best_it"), iters=r.get("iters"), anytime=r.get("anytime_dice"),
                   decoy_fp=r.get("decoy_fp"), val_hist=r.get("val_hist"), rescues=r.get("rescues", 0),
                   val_ged_k=r.get("val_ged_k"), val_ged_T=_read_val_T(os.path.dirname(p)) or None,
                   gpu=r.get("gpu"), amp=r.get("amp"),
                   concurrent=bool(r.get("concurrent", False)), version=r.get("version"),
                   fp32=r.get("fp32", False), cost_src="corrida", micro=mem.get("micro", 1))
        # Las columnas "16" y "100" son el S menor y mayor evaluados (16 y 100 en paper/piloto; otros en pruebas).
        Sl = sorted(int(s) for s in (r.get("S_list") or [16, 100]))
        lo, hi = Sl[0], Sl[-1]
        row["S_lo"], row["S_hi"] = lo, (hi if hi != lo else None)
        row["keymap"] = {}
        for key in list(METRIC_INFO) + ["ece"]:
            src_key = key
            for fam in ("ged", "div", "hm_rep", "hm_rect"):
                if key in (fam + "16", fam + "100"):
                    S = lo if key.endswith("16") and not key.endswith("100") else (hi if hi != lo else None)
                    src_key = f"{fam}{S}" if S is not None else None
            row["keymap"][key] = src_key
            v = r.get(src_key) if src_key else None
            row[key] = float(v) if isinstance(v, (int, float)) and v is not None else float("nan")
        for S, src_S in ((16, lo), (100, hi if hi != lo else None)):
            ok = src_S is not None and r.get(f"macs{src_S}") is not None
            row[f"gmacs{S}"] = r[f"macs{src_S}"] / 1e9 if ok else float("nan")
            row[f"ms{S}"] = r.get(f"ms{src_S}", float("nan")) if ok else float("nan")
            if not _num(row[f"ms{S}"]):
                row[f"ms{S}"] = float("nan")
        rows.append(row)
    if isolated_costs and rows:
        _apply_bench(root, rows)
    return rows


def choose_bench(root, rows):
    """{dataset: (tag_gpu, banco)}: por dataset, la GPU con más métodos medidos (a igualdad, la medición más nueva)."""
    allb = load_bench(root)
    chosen = {}
    for ds in {r["dataset"] for r in rows}:
        meths = {r["method"] for r in rows if r["dataset"] == ds}
        best = None
        for tag, dss in allb.items():
            b = dss.get(ds)
            if not isinstance(b, dict) or not b.get("methods"):
                continue
            key = (len(set(b["methods"]) & meths), str(b.get("time", "")))
            if best is None or key > best[0]:
                best = (key, tag, b)
        if best:
            chosen[ds] = (best[1], best[2])
    return chosen


def _apply_bench(root, rows):
    chosen = choose_bench(root, rows)
    for r in rows:
        tag_b = chosen.get(r["dataset"])
        mb = tag_b[1]["methods"].get(r["method"]) if tag_b else None
        if not mb:
            continue
        b, tr = tag_b[1], mb.get("train", {})
        its = tr.get("it_per_s")
        iters = r.get("iters") or mb.get("iters")
        r.update(it_per_s=its, peak_mb=tr.get("peak_mb"), act_mb=tr.get("act_mb"), micro=tr.get("micro", 1),
                 train_min=(iters / its / 60) if its and iters else float("nan"), cost_src="aislado",
                 cost_gpu=b.get("gpu"), cost_amp=b.get("amp"), cost_torch=b.get("torch"))
        v = mb.get("variants", {}).get(r["config"])
        if not v:
            continue
        for S, src_S in ((16, r["S_lo"]), (100, r["S_hi"])):
            if src_S is None:
                continue
            if _num(v.get(f"ms{src_S}")):
                r[f"ms{S}"] = float(v[f"ms{src_S}"])
            if v.get(f"macs{src_S}") is not None and not _num(r.get(f"gmacs{S}")):
                r[f"gmacs{S}"] = v[f"macs{src_S}"] / 1e9
        for k in ("macs_first", "macs_extra", "params"):
            if r.get(k) is None and v.get(k) is not None:
                r[k] = v[k]


def _num(v):
    return isinstance(v, (int, float)) and v is not None and math.isfinite(v)


def aggregate(rows):
    """Media, desviación (entre semillas) y número de semillas por (dataset, configuración)."""
    keys = list(METRIC_INFO) + ["ece", "gmacs16", "gmacs100", "ms16", "ms100", "train_min", "eval_min", "it_per_s",
                                "peak_mb", "act_mb", "params", "macs_first", "macs_extra", "decoy_fp"]
    groups = {}
    for r in rows:
        groups.setdefault((r["dataset"], r["config"]), []).append(r)
    agg = {}
    for (ds, c), rs in groups.items():
        a = dict(dataset=ds, config=c, method=rs[0]["method"], tag=rs[0]["tag"], n=len(rs),
                 seeds=sorted(r["seed"] for r in rs), T=rs[0]["T"], k=rs[0]["k"], S_lo=rs[0]["S_lo"],
                 S_hi=rs[0]["S_hi"])
        for key in keys:
            vals = [r[key] for r in rs if _num(r.get(key))]
            a[key] = float(np.mean(vals)) if vals else float("nan")
            a[key + "_sd"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else (0.0 if vals else float("nan"))
        anys = [r["anytime"] for r in rs if r.get("anytime")]
        if anys and len({len(x) for x in anys}) == 1:
            a["anytime"] = np.mean(np.array(anys), 0).tolist()
        a["cost_src"] = "aislado" if all(r.get("cost_src") == "aislado" for r in rs) else "corrida"
        a["cost_gpu"] = rs[0].get("cost_gpu") if a["cost_src"] == "aislado" else None
        a["cost_amp"] = rs[0].get("cost_amp") if a["cost_src"] == "aislado" else None
        a["micro"] = max(int(r.get("micro") or 1) for r in rs)
        agg[(ds, c)] = a
    return agg


_PERIMAGE_CACHE = {}  # (archivo, clave) -> (mtime, arreglo): el análisis lee cada archivo de Drive una sola vez
_PERIMAGE_MASK = {}  # (v2.5.1) {dataset: máscara booleana sobre las imágenes de prueba}, para la sensibilidad de IMA++


def _perimage(rows, key):
    """Métrica por imagen de cada semilla ({semilla: arreglo}). rows: corridas del mismo (dataset, config).
    (v2.5.1) Con una máscara activa para el dataset (ver _masked), devuelve solo esas imágenes de prueba."""
    arrs = {}
    for r in rows:
        f = os.path.join(r["path"], f"perimage{r['tag']}.npz")
        k2 = r.get("keymap", {}).get(key, key)
        if not k2 or not os.path.exists(f):
            continue
        mt = os.path.getmtime(f)
        hit = _PERIMAGE_CACHE.get((f, k2))
        if hit is None or hit[0] != mt:
            with np.load(f) as z:
                hit = (mt, z[k2].astype(np.float64) if k2 in z.files else None)
            _PERIMAGE_CACHE[(f, k2)] = hit
        if hit[1] is not None:
            a = hit[1]
            m = _PERIMAGE_MASK.get(r.get("dataset"))
            if m is not None:
                if len(a) > len(m):
                    raise RuntimeError(f"{f} tiene {len(a)} imágenes de prueba y la máscara solo {len(m)}")
                a = a[m[:len(a)]]  # (con max_test se evalúan solo las primeras imágenes de prueba)
            arrs[r["seed"]] = a
    return arrs


class _masked:
    """(v2.5.1) `with _masked(ds, mascara):` todo el análisis de `ds` (paired_tests, mechanism, grouped_tests...) usa
    solo las imágenes de prueba con mascara=True. Al salir se restablece lo que había."""

    def __init__(self, ds, mask):
        self.ds, self.mask = ds, np.asarray(mask, bool)

    def __enter__(self):
        self.old = _PERIMAGE_MASK.get(self.ds)
        _PERIMAGE_MASK[self.ds] = self.mask
        return self

    def __exit__(self, *exc):
        if self.old is None:
            _PERIMAGE_MASK.pop(self.ds, None)
        else:
            _PERIMAGE_MASK[self.ds] = self.old
        return False


def _holm(ps):
    idx = np.argsort(ps)
    out, run = np.empty(len(ps)), 0.0
    for rank, i in enumerate(idx):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        out[i] = run
    return out


def paired_tests(rows, ref=REF, metrics=TEST_METRICS, n_boot=2000, seed=0, ref_by_ds=None):
    """Para cada dataset y configuración: diferencia (nuestro - otro) por imagen, promediando las semillas comunes;
    IC 95% por bootstrap de imágenes, Wilcoxon pareado y corrección de Holm (por dataset y métrica)."""
    from scipy.stats import wilcoxon
    by = {}
    for r in rows:
        by.setdefault((r["dataset"], r["config"]), []).append(r)
    out = []
    boot_idx = {}
    wanted = set(MAIN_ORDER + ABL_ORDER)
    for ds in _ds_sorted({r["dataset"] for r in rows}):
        if ref_by_ds is not None and ds not in ref_by_ds:
            continue
        r0 = (ref_by_ds or {}).get(ds, ref)
        if (ds, r0) not in by:
            continue
        for key in metrics:
            ref_arr = _perimage(by[(ds, r0)], key)
            if not ref_arr:
                continue
            block = []
            for (d2, c), rs in sorted(by.items()):
                if d2 != ds or c == r0 or c not in wanted:
                    continue
                oth = _perimage(rs, key)
                common = sorted(set(ref_arr) & set(oth))
                common = [s for s in common if len(ref_arr[s]) == len(oth[s])]
                if not common:
                    continue
                a = np.mean([ref_arr[s] for s in common], 0)
                b = np.mean([oth[s] for s in common], 0)
                ok = np.isfinite(a) & np.isfinite(b)
                d = a[ok] - b[ok]
                if len(d) < 5:
                    continue
                if len(d) not in boot_idx:  # mismos remuestreos para todas las pruebas (números aleatorios comunes)
                    boot_idx[len(d)] = np.random.default_rng(seed).integers(0, len(d), (n_boot, len(d)))
                boots = d[boot_idx[len(d)]].mean(1)
                try:
                    p = float(wilcoxon(d, zero_method="zsplit").pvalue) if np.any(d != 0) else 1.0
                except ValueError:
                    p = 1.0
                block.append(dict(dataset=ds, ref=r0, config=c, metric=key, n_seeds=len(common), n_images=int(ok.sum()),
                                  ours=float(a[ok].mean()), other=float(b[ok].mean()), diff=float(d.mean()),
                                  lo=float(np.percentile(boots, 2.5)), hi=float(np.percentile(boots, 97.5)), p=p))
            if block:
                ph = _holm(np.array([x["p"] for x in block]))
                for x, q in zip(block, ph):
                    x["p_holm"] = float(q)
                out += block
    return out


def _fmt(a, key, digits=3):
    m, s = a.get(key, float("nan")), a.get(key + "_sd", float("nan"))
    if not _num(m):
        return "–"
    return f"{m:.{digits}f}" + (f" ± {s:.{digits}f}" if a["n"] > 1 and _num(s) else "")


def _fmt_cost(v):
    if not _num(v):
        return "–"
    return f"{v:.0f}" if v >= 100 else (f"{v:.1f}" if v >= 10 else f"{v:.2f}")


def _best(rows_ds, key):
    hib = METRIC_INFO.get(key, ("", False))[1]
    vals = [(a[key], a["config"]) for a in rows_ds if _num(a.get(key))]
    if not vals or hib is None:
        return None
    return (max if hib else min)(vals)[1]


TABLE_COLS = [("ged16", "GED 16 ↓"), ("ged100", "GED 100 ↓"), ("hm_rect100", "HM-IoU rect. ↑"),
              ("hm_rep16", "HM-IoU repl. ↑"), ("dice_fssn", "Dice ↑"), ("dice_exp", "Dice esp. ↑"), ("ncc", "NCC ↑"),
              ("ece", "ECE ↓"), ("div100", "Diversidad")]


def _sig_marks(tests, ds):
    """{(config, métrica): '▲' si el nuestro es significativamente mejor, '▼' si peor (Holm < 0.05)}"""
    marks = {}
    for t in tests:
        if t["dataset"] != ds or t.get("p_holm", 1) >= 0.05:
            continue
        hib = METRIC_INFO.get(t["metric"], ("", None))[1]
        if hib is None:
            continue
        ours_better = (t["diff"] > 0) if hib else (t["diff"] < 0)
        marks[(t["config"], t["metric"])] = "▲" if ours_better else "▼"
    return marks


def write_tables(root, agg, tests, outdir, best_refs=None, tests_best=None):
    os.makedirs(outdir, exist_ok=True)
    dss = _ds_sorted({a["dataset"] for a in agg.values()})
    sl = sorted({(a.get("S_lo"), a.get("S_hi")) for a in agg.values()} - {(16, 100), (16, None)}, key=str)
    md = ["# Resultados (media ± desviación entre semillas)\n" + (
        f"\n> Nota: en este preset las columnas '16' y '100' corresponden a S = {sl} muestras.\n" if sl else ""),
          "▲/▼ junto a un valor: el caminito (`cam_dec`) es significativamente mejor/peor que ese método en esa "
          "métrica (Wilcoxon pareado por imagen, corrección de Holm, p < 0.05). En **negrita**, el mejor de la "
          "columna. GMACs y ms son por imagen e incluyen todas las muestras.\n"]
    for ds in dss:
        rows_ds = [agg[(ds, c)] for c in MAIN_ORDER if (ds, c) in agg]
        rows_ds += [a for (d2, c), a in sorted(agg.items()) if d2 == ds and c not in MAIN_ORDER + ABL_ORDER
                    and a["method"] not in ABL_ORDER + MECH_METHODS + BUDGET_METHODS]
        if not rows_ds:
            continue
        marks = _sig_marks(tests, ds)
        md.append(f"\n## {DS_NAMES.get(ds, ds)}\n")
        md.append("| Método | " + " | ".join(h for _, h in TABLE_COLS) + " | GMACs (16) | GMACs (100) | ms (100) | "
                  "Parámetros | Semillas |")
        md.append("|---" * (len(TABLE_COLS) + 6) + "|")
        best = {k: _best(rows_ds, k) for k, _ in TABLE_COLS}
        for a in rows_ds:
            cells = []
            for k, _ in TABLE_COLS:
                v = _fmt(a, k)
                if best.get(k) == a["config"] and v != "–":
                    v = f"**{v}**"
                cells.append(v + marks.get((a["config"], k), ""))
            cells += [_fmt_cost(a["gmacs16"]), _fmt_cost(a["gmacs100"]), _fmt_cost(a["ms100"]),
                      f"{a['params'] / 1e6:.1f}M" if _num(a["params"]) else "–", str(a["n"])]
            md.append(f"| {_lab(a)} | " + " | ".join(cells) + " |")
        abl = [agg[(ds, c)] for c in ABL_ORDER if (ds, c) in agg]
        if len(abl) > 2:
            md.append(f"\n**Ablaciones del caminito ({DS_NAMES.get(ds, ds)})**\n")
            md.append("| Variante | GED 16 ↓ | GED 100 ↓ | HM-IoU rect. ↑ | Dice ↑ | NCC ↑ | GMACs (100) | Semillas |")
            md.append("|---|---|---|---|---|---|---|---|")
            for a in abl:
                md.append(f"| {_lab(a)} | {_fmt(a, 'ged16')} | {_fmt(a, 'ged100')} | "
                          f"{_fmt(a, 'hm_rect100')} | {_fmt(a, 'dice_fssn')} | {_fmt(a, 'ncc')} | "
                          f"{_fmt_cost(a['gmacs100'])} | {a['n']} |")
        eff = [a for a in rows_ds + abl if a["tag"] == ""]
        if eff:
            md.append(f"\n**Costo de entrenamiento e inferencia ({DS_NAMES.get(ds, ds)})**\n")
            iso = [a for a in eff if a.get("cost_src") == "aislado"]
            if iso and len(iso) == len(eff):
                md.append(f"Medido de forma aislada (un solo proceso en la GPU) en {iso[0].get('cost_gpu')}, precisión "
                          f"{iso[0].get('cost_amp')}. Entrenamiento = iteraciones ÷ it/s (sin validaciones).\n")
            elif iso:
                md.append("Aviso: solo algunos métodos tienen costo medido de forma aislada; el resto viene de cada "
                          "corrida (puede mezclar GPUs). Corre 🚀 en la GPU del paper para completar la medición.\n")
            else:
                md.append("Aviso: costos tomados de cada corrida; si las corridas usaron GPUs distintas, latencia e it/s "
                          "no son comparables entre métodos. La v2.2 los mide aparte, aislados, al correr 🚀.\n")
            md.append("| Método | GMACs 1a muestra | GMACs por muestra extra | ms/imagen (16) | ms/imagen (100) | "
                      "Entrenamiento (min) | it/s | Memoria pico entren. (MB) | Activaciones (MB) |")
            md.append("|---|---|---|---|---|---|---|---|---|")
            seen = set()
            for a in eff:
                if a["config"] in seen:
                    continue
                seen.add(a["config"])
                part = f" (lote en {a['micro']} partes)" if int(a.get("micro") or 1) > 1 else ""
                md.append(f"| {_lab(a)} | {_fmt_cost((a['macs_first'] or 0) / 1e9)} | "
                          f"{_fmt_cost((a['macs_extra'] or 0) / 1e9)} | {_fmt_cost(a['ms16'])} | {_fmt_cost(a['ms100'])} | "
                          f"{_fmt_cost(a['train_min'])} | {_fmt_cost(a['it_per_s'])} | {_fmt_cost(a['peak_mb'])}{part} | "
                          f"{_fmt_cost(a['act_mb'])} |")
    md.append("\n" + LITERATURE_MD)
    with open(os.path.join(outdir, "tablas.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    # comparaciones pareadas
    cm = ["# Comparaciones pareadas contra el caminito (`cam_dec`)\n",
          "Δ = nuestro − otro, promediando semillas comunes por imagen; IC 95% por bootstrap de imágenes; p de Wilcoxon "
          "pareado y p corregido por Holm (por dataset y métrica). En GED y Brier, Δ < 0 favorece al nuestro; en el "
          "resto, Δ > 0.\n"]
    for ds in dss:
        tt = [t for t in tests if t["dataset"] == ds]
        if not tt:
            continue
        cm.append(f"\n## {DS_NAMES.get(ds, ds)}\n")
        cm.append("| Contra | Métrica | Nuestro | Otro | Δ | IC 95% | p | p (Holm) | Semillas | Imágenes |")
        cm.append("|---|---|---|---|---|---|---|---|---|---|")
        order = {c: i for i, c in enumerate(MAIN_ORDER + ABL_ORDER)}
        for t in sorted(tt, key=lambda x: (TEST_METRICS.index(x["metric"]), order.get(x["config"], 99))):
            cm.append(f"| {label(t['config'])} | {METRIC_INFO[t['metric']][0]} | {t['ours']:.4f} | {t['other']:.4f} | "
                      f"{t['diff']:+.4f} | [{t['lo']:+.4f}, {t['hi']:+.4f}] | {t['p']:.2g} | {t['p_holm']:.2g} | "
                      f"{t['n_seeds']} | {t['n_images']} |")
    with open(os.path.join(outdir, "comparaciones.md"), "w") as f:
        f.write("\n".join(cm) + "\n")
    # CSV con todo lo agregado y LaTeX de la tabla principal
    keys = sorted({k for a in agg.values() for k in a if not isinstance(a[k], (list, dict))})
    with open(os.path.join(outdir, "agregado.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for a in agg.values():
            w.writerow({k: a.get(k) for k in keys})
    with open(os.path.join(outdir, "tabla_paper.tex"), "w") as f:
        f.write(_latex(agg, tests, dss, best_refs, tests_best))


def _latex(agg, tests, dss, best_refs=None, tests_best=None):
    cols = [("ged16", "GED$_{16}\\downarrow$"), ("ged100", "GED$_{100}\\downarrow$"),
            ("hm_rect100", "HM-IoU$\\uparrow$"), ("dice_fssn", "Dice$\\uparrow$"), ("ncc", "NCC$\\uparrow$")]
    out = ["% Generado por flowseg " + __version__ + " (requiere \\usepackage{booktabs})",
           "\\begin{table}[t]\\centering\\small", "\\setlength{\\tabcolsep}{3pt}",
           "\\begin{tabular}{l" + "c" * (len(cols) + 1) + "}", "\\toprule",
           "Method & " + " & ".join(h for _, h in cols) + " & GMACs$_{100}$ \\\\"]
    for ds in dss:
        rows_ds = [agg[(ds, c)] for c in MAIN_ORDER if (ds, c) in agg and agg[(ds, c)]["tag"] == ""]
        if not rows_ds:
            continue
        ours = (best_refs or {}).get(ds, REF)
        if ours != REF and (ds, ours) in agg:  # el caminito con k elegido en validación, justo después de k=1
            i = next((j for j, a in enumerate(rows_ds) if a["config"] == REF), len(rows_ds) - 1)
            rows_ds.insert(i + 1, agg[(ds, ours)])
            marks = _sig_marks([t for t in (tests_best or []) if t.get("ref") == ours], ds)
        else:
            marks = _sig_marks(tests, ds)
        best = {k: _best(rows_ds, k) for k, _ in cols}
        out += ["\\midrule", f"\\multicolumn{{{len(cols) + 2}}}{{l}}{{\\textit{{{DS_NAMES.get(ds, ds)}}}}} \\\\"]
        for a in rows_ds:
            cells = []
            for k, _ in cols:
                m, s = a.get(k), a.get(k + "_sd")
                if not _num(m):
                    cells.append("--")
                    continue
                v = f"{m:.3f}" + (f"\\scriptsize{{$\\pm${s:.3f}}}" if a["n"] > 1 and _num(s) else "")
                if best.get(k) == a["config"]:
                    v = "\\textbf{" + v + "}"
                mk = marks.get((a["config"], k))
                cells.append(v + ("$^\\dagger$" if mk else ""))
            name = paper_name(a["config"])
            if a["config"] == ours:
                name = "\\textbf{" + name + "}" + ("$^\\ast$" if ours != REF else "")
            out.append(f"{name} & " + " & ".join(cells) + f" & {_fmt_cost(a['gmacs100'])} \\\\")
    out += ["\\bottomrule", "\\end{tabular}",
            "\\caption{Mean $\\pm$ std over seeds. Ours in bold; $^\\ast$: number of sub-steps per head chosen on the "
            "validation set. $^\\dagger$: significant difference w.r.t.\\ ours (paired Wilcoxon over test images, "
            "Holm-corrected, $p<0.05$). GMACs per image for 100 samples.}", "\\end{table}"]
    return "\n".join(out) + "\n"


def val_k_table(rows, method=REF):
    """{(dataset, semilla): {k: GED de validación}} uniendo lo guardado en todas las variantes de cada corrida (las
    corridas de la v2.3 tienen k = 1, 2, 4 en sus resultados viejos y la v2.4 les agrega k = 8)."""
    tab = {}
    for r in rows:
        if r["method"] == method and r.get("val_ged_k"):
            d = tab.setdefault((r["dataset"], r["seed"]), {})
            for k, v in r["val_ged_k"].items():
                if _num(v):
                    d[int(k)] = float(v)
    return tab


def best_k_refs(rows, method=REF):
    """Por dataset: configuración del caminito con el número de subpasos k elegido por GED de VALIDACIÓN
    (promedio entre semillas). Así se elige sin mirar la prueba. Solo compiten los k medidos en TODAS las semillas
    que tienen resultados de prueba con ese k."""
    out = {}
    tab = val_k_table(rows, method)
    for ds in {r["dataset"] for r in rows}:
        per = {s: v for (d, s), v in tab.items() if d == ds}
        if not per:
            continue
        tested = {r["k"] for r in rows if r["dataset"] == ds and r["method"] == method and r.get("k")}
        ks = set.intersection(*(set(v) for v in per.values())) & {int(k) for k in tested}
        if not ks:
            continue
        kb = min(ks, key=lambda k: (np.mean([v[k] for v in per.values()]), k))
        out[ds] = _cfg_k(method, kb)
    return out


SCHEME_METHODS = (REF, "cam_dec_local")  # análisis secundario (v2.4.3): entrenamiento global (principal) o local
SCHEME_RULE_DATE = "22 de octubre de 2026"


def best_scheme_refs(rows, methods=SCHEME_METHODS):
    """Análisis SECUNDARIO (v2.4.3, no pre-registrado; la idea salió de la figura de REFUGE). Por dataset, la
    configuración del caminito —entrenamiento global o local por tramos, y k— con menor GED de VALIDACIÓN promedio
    entre semillas. Compiten las k medidas en todas las semillas de cada método que además tienen resultados de
    prueba con esa k. Empate: gana el global (el método principal) y luego la k menor.
    Devuelve ({dataset: configuración}, {dataset: [(GED de validación, método, k, semillas), ...]})."""
    sel, table = {}, {}
    for ds in _ds_sorted({r["dataset"] for r in rows}):
        cands = []
        for mi, m in enumerate(methods):
            per = {s: v for (d, s), v in val_k_table(rows, m).items() if d == ds}
            if not per:
                continue
            tested = {_split_k(r["config"])[1] for r in rows if r["dataset"] == ds and r["method"] == m}
            for k in sorted(set.intersection(*(set(v) for v in per.values())) & tested):
                cands.append((float(np.mean([v[k] for v in per.values()])), mi, k, m, len(per)))
        if cands:
            v, mi, k, m, n = min(cands)
            sel[ds] = _cfg_k(m, k)
            table[ds] = [(c[0], c[3], c[2], c[4]) for c in cands]
    return sel, table


def scheme_md(sel, table, agg, tests_sch, outdir):
    """Escribe secundario_entrenamiento.md y devuelve el resumen para claims.md."""
    L = ["# Análisis secundario: elegir también el entrenamiento (global o local) con validación\n",
         f"**Regla, fijada el {SCHEME_RULE_DATE} antes de evaluar la variante local con k = 8 y antes de estas "
         "pruebas:** en cada dataset se elige, entre el caminito con entrenamiento global (el principal) y con "
         "entrenamiento local por tramos, cada uno con k = 1, 2, 4 u 8, la configuración con menor GED de validación "
         "promedio entre semillas (empate: el global y luego la k menor). Esa configuración se compara contra los "
         "demás métodos con las mismas pruebas y criterios de `claims.md`.\n",
         "**Es un análisis secundario, no pre-registrado.** La idea salió de ver que en REFUGE la variante local con "
         "k = 4 quedaba por debajo de SSN y Flow-SSN en la prueba. El resultado principal del paper sigue siendo el del "
         "entrenamiento global con k elegida en validación; esto se reporta aparte y como tal.\n"]
    summary = []
    tmap = {(t["dataset"], t["config"], t["metric"]): t for t in tests_sch}
    for ds in _ds_sorted(sel):
        c = sel[ds]
        L.append(f"\n## {DS_NAMES.get(ds, ds)}\n")
        ks = sorted({k for _, _, k, _ in table[ds]})
        L += ["| Entrenamiento | " + " | ".join(f"k={k}" for k in ks) + " | Semillas |",
              "|---|" + "---|" * len(ks) + "---|"]
        for m in SCHEME_METHODS:
            vals = {k: (v, n) for v, mm, k, n in table[ds] if mm == m}
            if not vals:
                continue
            cells = []
            for k in ks:
                if k not in vals:
                    cells.append("–")
                else:
                    txt = f"{vals[k][0]:.4f}"
                    cells.append(f"**{txt}** ★" if _cfg_k(m, k) == c else txt)
            n = max(nn for _, nn in vals.values())
            L.append(f"| {'global (principal)' if m == REF else 'local por tramos'} | " + " | ".join(cells) + f" | {n} |")
        L.append(f"\nGED de **validación**, promedio entre semillas. ★ = la elegida: **{label(c)}**.\n")
        a = agg.get((ds, c))
        if not a:
            continue
        L.append("Con la configuración elegida, en la **prueba**:\n")
        L += _claims_block(ds, c, agg, tests_sch, full=False)
        key = "ged100" if _num(a.get("ged100")) else "ged16"
        vs = []
        for rv in ("flowssn", "ssn"):
            t, b = tmap.get((ds, rv, key)), agg.get((ds, rv))
            if t and b:
                vs.append(f"vs {_lab(b)} {_verdict(t)} (Δ {t['diff']:+.4f} [{t['lo']:+.4f}, {t['hi']:+.4f}])")
        summary.append(f"- **{DS_NAMES.get(ds, ds)}:** elegida {label(c)}, GED({key[3:]}) {_fmt(a, key, 4)}"
                       + ("; " + "; ".join(vs) if vs else "") + ".")
    L += ["\n## Resumen\n"] + summary + [
        "\n**Cómo usarlo:** solo como resultado secundario y diciendo que la regla se fijó después de ver la figura de "
        "REFUGE. Si en un dataset la elegida es la local, el claim es sobre esa configuración, no sobre el método "
        "principal."]
    with open(os.path.join(outdir, "secundario_entrenamiento.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    return summary


# ---------------------------------------------------------------- pasos de FM y Flow-SSN elegidos en validación (v2.5)
T_METHODS = ("fm", "flowssn")


def _cfg_T(method, T, rows, ds):
    """Configuración de `method` evaluada con T pasos en `ds` ('fm' si T=8, 'fm_T16', 'flowssn_T10'...) o None."""
    for r in rows:
        if r["dataset"] == ds and r["method"] == method and r.get("T") is not None and int(r["T"]) == int(T):
            return r["config"]
    return None


def val_T_table(rows, method):
    """{(dataset, semilla): {T: GED de validación}} sacado de val_T.json (v2.5)."""
    tab = {}
    for r in rows:
        if r["method"] == method and r.get("val_ged_T"):
            d = tab.setdefault((r["dataset"], r["seed"]), {})
            for T, v in r["val_ged_T"].items():
                if _num(v):
                    d[int(T)] = float(v)
    return tab


def best_T_refs(rows, methods=T_METHODS):
    """(v2.5) Por (dataset, método): la configuración con el T de inferencia de menor GED de VALIDACIÓN promedio
    entre semillas; empate: el T menor (más barato). Es la misma regla que elige la k del caminito. Compiten los T
    medidos en todas las semillas que además tienen resultados de prueba. Devuelve ({(ds, m): config}, tablas)."""
    sel, tables = {}, {}
    for m in methods:
        tab = val_T_table(rows, m)
        for ds in _ds_sorted({d for d, _ in tab}):
            per = {s: v for (d, s), v in tab.items() if d == ds}
            n_runs = len({r["seed"] for r in rows if r["dataset"] == ds and r["method"] == m})
            if len(per) < n_runs:  # falta el GED de validación de alguna semilla: no se elige con media parcial
                tables[(ds, m)] = dict(incomplete=(len(per), n_runs))
                continue
            tested = {int(r["T"]) for r in rows if r["dataset"] == ds and r["method"] == m and r.get("T") is not None}
            Ts = set.intersection(*(set(v) for v in per.values())) & tested
            if not Ts:
                continue
            stats = {T: (float(np.mean([v[T] for v in per.values()])),
                         float(np.std([v[T] for v in per.values()], ddof=1)) if len(per) > 1 else 0.0, len(per))
                     for T in sorted(Ts)}
            Tb = min(Ts, key=lambda T: (stats[T][0], T))
            c = _cfg_T(m, Tb, rows, ds)
            if c:
                sel[(ds, m)] = c
                tables[(ds, m)] = dict(stats=stats, T=Tb, config=c)
    return sel, tables


def baselines_T_md(agg, best_refs, tests_k, sel, tables, outdir):
    """pasos_baselines.md: GED de validación por T de FM y Flow-SSN, el T elegido y la comparación pareada contra el
    caminito con su k elegido. Devuelve el resumen para claims.md."""
    L = ["# Pasos de FM y Flow-SSN elegidos con validación (v2.5)\n",
         "**Regla (la misma que elige la k del caminito):** en cada dataset, para FM y para Flow-SSN, se elige el T de "
         "inferencia con menor GED(16) de validación promedio entre semillas (las mismas imágenes de validación que "
         "para k; empate: el T menor). Compiten los T que también se evaluaron en la prueba: FM T ∈ {1, 2, 4, 8, 16} y "
         "Flow-SSN T ∈ {10, 50}. No se reentrena nada: cada corrida usa su best.pt.\n",
         "FM con un T distinto de 8 solo se evaluó en la prueba con 16 muestras: contra ella la comparación es en "
         "GED(16).\n"]
    summary = []
    tm = {(t["dataset"], t["config"], t["metric"]): t for t in tests_k}
    for ds in _ds_sorted({d for d, _ in tables}):
        ref = best_refs.get(ds, REF)
        L.append(f"\n## {DS_NAMES.get(ds, ds)} (caminito: {label(ref)})\n")
        parts = []
        for m in T_METHODS:
            tb = tables.get((ds, m))
            if not tb:
                continue
            nm = "FM estándar" if m == "fm" else "Flow-SSN"
            if tb.get("incomplete"):
                h, n = tb["incomplete"]
                L.append(f"**{nm}:** falta el GED de validación por T en {n - h} de {n} semillas (vuelve a correr la "
                         "celda 🚀); todavía no se elige T.\n")
                parts.append(f"{nm}: falta el GED de validación en {n - h} de {n} semillas")
                continue
            Ts = sorted(tb["stats"])
            L += [f"**{nm}**, GED(16) de validación (media ± desviación entre semillas; ★ = elegido):\n",
                  "| " + " | ".join(f"T={T}" for T in Ts) + " | Semillas |", "|" + "---|" * (len(Ts) + 1)]
            cells = []
            for T in Ts:
                mu, sd, _ = tb["stats"][T]
                txt = f"{mu:.4f} ± {sd:.4f}"
                cells.append(f"**{txt}** ★" if T == tb["T"] else txt)
            L.append("| " + " | ".join(cells) + f" | {tb['stats'][Ts[0]][2]} |")
            c, a = tb["config"], agg.get((ds, tb["config"]))
            same = c == m
            L.append(f"\nElegido: **T = {tb['T']}**" + (" (el mismo de las tablas principales)." if same else "."))
            vs = []
            for key in ("ged100", "ged16"):
                t = tm.get((ds, c, key))
                if t and a and _num(a.get(key)):
                    vs.append(f"GED({key[3:]}) {a[key]:.4f}; Δ (caminito − {nm}) = {t['diff']:+.4f} "
                              f"[{t['lo']:+.4f}, {t['hi']:+.4f}], p(Holm) = {t['p_holm']:.2g} → {_verdict(t)}")
            L += [f"- {v}" for v in vs] + [""]
            parts.append(f"{nm} elige T={tb['T']}" + (" (el mismo de las tablas)" if same else "") + ": "
                         + (vs[0] if vs else "sin prueba pareada"))
        if parts:
            summary.append(f"- **{DS_NAMES.get(ds, ds)}:** " + "; ".join(parts) + ".")
    L += ["\n## Resumen\n"] + summary
    with open(os.path.join(outdir, "pasos_baselines.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    return summary


# ---------------------------------------------------------------- grupos (paciente / serie) y estadística por grupos (v2.5)
GROUP_LEVELS = ("paciente", "serie", "lesion", "sintetico")  # del más grueso al más fino: se usa el primero disponible
GROUP_LEVEL_TXT = {"paciente": "paciente", "serie": "serie de TC", "lesion": "lesión", "sintetico": "grupo sintético",
                   "imagen": "imagen (sin grupos)"}
_LIDC_PATIENT_RX = re.compile(r"LIDC-IDRI-\d{4}")


def groups_path(data_dir, ds):
    return os.path.join(data_dir, f"grupos_{ds}.npz")


def load_groups(data_dir, ds):
    """{'labels': grupo de cada imagen de prueba (en el orden del .npz), 'level', 'n', 'meta'} o None."""
    if not data_dir:
        return None
    p = groups_path(data_dir, ds)
    if not os.path.exists(p):
        return None
    try:
        with np.load(p, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            level = meta["level"]
            labels = np.asarray(z[f"te_{level}"]).astype(str)
    except Exception as e:  # noqa: BLE001
        print(f"(no pude leer {p}: {e!r})")
        return None
    return dict(labels=labels, level=level, n=int(len(np.unique(labels))), meta=meta)


def _save_groups(path, levels, info):
    level = next((lv for lv in GROUP_LEVELS if lv in levels), next(iter(levels)))
    meta = dict(info, level=level, levels={lv: int(len(np.unique(v))) for lv, v in levels.items()},
                n_images=int(len(levels[level])), version=__version__, time=time.strftime("%Y-%m-%d %H:%M:%S"))
    arrays = {f"te_{lv}": np.asarray(v).astype(str) for lv, v in levels.items()}
    _atomic_savez(path, meta=np.array(json.dumps(meta)), **arrays)
    return meta


def _check_same(X_new, X_npz, what):
    """Compara ~16 imágenes repartidas en el conjunto: deben ser idénticas a las del .npz ya procesado."""
    if X_new.shape[0] != X_npz.shape[0]:
        raise RuntimeError(f"{what}: {X_new.shape[0]} imágenes de prueba contra {X_npz.shape[0]} en el .npz; no "
                           "coinciden, así que no uso grupos.")
    idx = sorted(set(np.linspace(0, X_npz.shape[0] - 1, min(16, X_npz.shape[0])).astype(int).tolist()))
    bad = [i for i in idx if not np.array_equal(np.asarray(X_new[i]), np.asarray(X_npz[i]))]
    if bad:
        raise RuntimeError(f"{what}: {len(bad)} de {len(idx)} imágenes revisadas no coinciden con el .npz; no uso grupos.")
    return len(idx)


def _groups_lidc(npz, data_dir, raw_dir, log=print):
    """Serie de TC (y paciente, si el pickle lo dice) de cada corte de prueba, rehaciendo el split con el pickle."""
    with np.load(npz) as z:
        meta = json.loads(str(z["meta"]))
        x_te = z["x_te"]
    search = [os.environ.get("FLOWSEG_LIDC_PICKLE_DIR"), os.path.join(data_dir, "raw"), raw_dir]
    pick = _find(search, ["*.pickle", "*.pkl"])
    if not pick:
        pdir = os.path.join(raw_dir, "lidc_pickle")
        os.makedirs(pdir, exist_ok=True)
        log("   bajando el pickle estándar de LIDC (Knegt, Google Drive, ≈3.4 GB; unos minutos)...")
        try:
            gdown = _ensure_pkg("gdown")
            gdown.download_folder(url=LIDC_PICKLE_FOLDER, output=pdir, quiet=False, remaining_ok=True)
        except Exception as e:  # noqa: BLE001
            log(f"   gdown falló: {e}")
        pick = _find([pdir], ["*.pickle", "*.pkl"])
    if not pick:
        raise RuntimeError("no pude bajar el pickle de LIDC (Google Drive suele limitar las descargas de archivos "
                           f"populares). Bájalo a mano de {LIDC_PICKLE_FOLDER}, súbelo a "
                           f"{os.path.join(data_dir, 'raw')}/ y vuelve a correr esta celda")
    data = {}
    for p in pick:
        log(f"   leyendo {os.path.basename(p)} ({os.path.getsize(p) / 1e6:.0f} MB)...")
        data.update(_read_big_pickle(p))
    keys = sorted(data.keys(), key=str)
    series = [str(data[k]["series_uid"]) for k in keys]
    part = lidc_split_series(series, int(meta.get("split_seed", 0)))
    ks = [k for k, sid in zip(keys, series) if sid in part["te"]]
    size = x_te.shape[-1]
    if len(ks) != x_te.shape[0]:
        raise RuntimeError(f"el pickle da {len(ks)} cortes de prueba y lidc.npz tiene {x_te.shape[0]}")
    idx = sorted(set(np.linspace(0, len(ks) - 1, min(16, len(ks))).astype(int).tolist()))
    sub = np.stack([_fit(np.asarray(data[ks[i]]["image"], np.float32), size)[None] for i in idx]).astype(np.float16)
    n_chk = _check_same(sub, x_te[idx], "LIDC")
    levels = {"serie": np.array([str(data[k]["series_uid"]) for k in ks])}
    pats = []
    for k in ks:
        v, pid = data[k], None
        for f in ("patient_id", "patient", "PatientID", "pid"):
            if isinstance(v, dict) and v.get(f) is not None:
                pid = str(v[f])
                break
        if pid is None:
            mm = _LIDC_PATIENT_RX.search(str(k))
            pid = mm.group(0) if mm else None
        pats.append(pid)
    if all(pats):  # el paciente solo vale si cada serie cae en un único paciente
        sp = {}
        for s_, p_ in zip(levels["serie"], pats):
            sp.setdefault(s_, set()).add(p_)
        if all(len(v) == 1 for v in sp.values()):
            levels["paciente"] = np.array(pats)
    ex_key = str(ks[0])[:80]
    out = dict(source="pickle de Knegt: series_uid de cada corte de prueba" + (" y paciente" if "paciente" in levels
                                                                              else ""),
               checked_images=n_chk, example_key=ex_key)
    if "paciente" in levels:  # la partición es por serie: un paciente con dos series puede quedar a ambos lados
        trp = set()
        for k, sid in zip(keys, series):
            if sid in part["te"]:
                continue
            v, pid = data[k], None
            for f in ("patient_id", "patient", "PatientID", "pid"):
                if isinstance(v, dict) and v.get(f) is not None:
                    pid = str(v[f])
                    break
            if pid is None:
                mm = _LIDC_PATIENT_RX.search(str(k))
                pid = mm.group(0) if mm else None
            if pid:
                trp.add(pid)
        shared = int(sum(1 for p_ in levels["paciente"] if p_ in trp))
        out.update(fuga=dict(n_test=len(ks), paciente=shared, sin_paciente=0))
        log(f"   {shared} de {len(ks)} cortes de prueba son de pacientes con otra serie en entrenamiento o validación")
    del data
    return levels, out


def _groups_lidc_hpu(npz, data_dir, raw_dir, log=print):
    """Paciente de cada recorte de prueba: la carpeta de images/ donde está (y la lesión, si el nombre la dice)."""
    with np.load(npz) as z:
        x_te = z["x_te"]
    work = os.path.join(raw_dir, "lidc_hpu")
    ex = os.path.join(work, "x")
    flag = os.path.join(ex, ".test_ok")
    if not os.path.exists(flag):
        tgz = os.path.join(work, "test.tar.gz")
        url = LIDC_HPU_URL.format(split="test")
        if not os.path.exists(tgz):
            log("   bajando los recortes de prueba de DeepMind para saber de qué paciente es cada uno...")
            try:
                _download(url, tgz)
            except Exception:  # noqa: BLE001
                if url.startswith("https://storage.googleapis.com/") and shutil.which("gsutil"):
                    subprocess.run(["gsutil", "-q", "cp", "gs://" + url[len("https://storage.googleapis.com/"):], tgz])
                if not os.path.exists(tgz):
                    raise
        _extract(tgz, ex)
        open(flag, "w").close()
    X, _, paths = _lidc_hpu_split(ex, "test", x_te.shape[-1], return_paths=True)
    n_chk = _check_same(X, x_te, "recortes HPU")
    sep_img = f"{os.sep}images{os.sep}"
    pats = []
    for p in paths:
        rel = p.rsplit(sep_img, 1)[1]
        parts = rel.split(os.sep)
        mm = _LIDC_PATIENT_RX.search(rel)
        pid = mm.group(0) if mm else (parts[0] if len(parts) > 1 else None)
        pats.append(pid)
    if not all(pats):
        raise RuntimeError(f"no encontré el paciente en las rutas (ejemplo: {paths[0]})")
    levels = {"paciente": np.array(pats)}
    return levels, dict(source="carpeta de paciente de cada recorte de prueba (lidc_crops de DeepMind)",
                        checked_images=n_chk, example_path=os.path.relpath(paths[0], ex)[:100])


def _csv_patient_lesion(path):
    """{isic_id: (paciente, lesión)} de un CSV con una columna de id ISIC y columnas cuyo nombre contenga 'patient' o
    'lesion' (vacío si el CSV no las tiene)."""
    out = {}
    with open(path, newline="", encoding="utf-8", errors="ignore") as f:
        rd = csv.DictReader(f)
        cols = rd.fieldnames or []
        low = {c: c.lower().strip() for c in cols}
        cid = next((c for c in cols if low[c] in ("isic_id", "image_id", "image", "isic", "img_id")), None)
        cpat = next((c for c in cols if "patient" in low[c]), None)
        cles = next((c for c in cols if "lesion" in low[c]), None)
        if not cid or not (cpat or cles):
            return out
        for r in rd:
            i = (r.get(cid) or "").strip()
            mm = _ISIC_RX.search(i)
            if mm:
                out[mm.group(0)] = ((r.get(cpat) or "").strip() if cpat else "", (r.get(cles) or "").strip() if cles else "")
    return out


def _find_key(obj, names):
    """Primer valor no vacío de alguna de las claves `names` en un JSON anidado."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in names and isinstance(v, (str, int)) and str(v).strip():
                return str(v).strip()
        for v in obj.values():
            r = _find_key(v, names)
            if r:
                return r
    elif isinstance(obj, list):
        for v in obj:
            r = _find_key(v, names)
            if r:
                return r
    return None


def _isic_patient_lesion(isic_id, tries=3):
    for k in range(tries):
        try:
            j = json.loads(_http_get(ISIC_API.rstrip("/") + f"/images/{isic_id}/").decode("utf-8"))
            return (_find_key(j, ("patient_id",)) or "", _find_key(j, ("lesion_id",)) or "")
        except Exception:  # noqa: BLE001
            time.sleep(1.5 * (k + 1))
    return ("", "")


def _overlap(test_ids, train_ids, key):
    """Cuántas imágenes de prueba comparten `key` (paciente o lesión, no vacío) con alguna de entrenamiento o
    validación, y cuántas no se pudieron revisar (sin `key`)."""
    seen = {key[i] for i in train_ids if key.get(i)}
    return int(sum(1 for i in test_ids if key.get(i) and key[i] in seen)), int(sum(1 for i in test_ids if not key.get(i)))


def _ima_partition(npz, raw_dir, log=print):
    """(v2.5.1; antes era la primera mitad de _groups_ima) Baja los CSV de IMA++ de Zenodo, rehace la lista de
    imágenes de prueba en el orden de ima.npz (comprobando el número de anotadores de cada una) y la de entrenamiento
    + validación, y junta paciente y lesión de los CSV. Devuelve dict(ids, train_ids, info={isic_id: (paciente,
    lesión)}, how)."""
    with np.load(npz) as z:
        n_te = z["n_te"].astype(int)
        meta = json.loads(str(z["meta"]))
    rd = os.path.join(raw_dir, "ima")
    os.makedirs(rd, exist_ok=True)
    files = {}
    for f in ("seg_metadata_multiannotator_subset.csv", "seg_metadata.csv", "train.csv", "val.csv", "test.csv",
              "img_metadata.csv"):
        try:
            files[f] = _download(IMA_URL.format(f=f), os.path.join(rd, f), quiet=True)
        except Exception as e:  # noqa: BLE001
            log(f"   (no pude bajar {f}: {e})")
    meta_csv = files.get("seg_metadata_multiannotator_subset.csv") or files.get("seg_metadata.csv")
    if not meta_csv:
        raise RuntimeError("faltan los metadatos de las segmentaciones de IMA++ en Zenodo")
    groups = {}
    with open(meta_csv, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):  # mismas reglas que prepare_ima
            sid, sf, ann = r.get("ISIC_id") or r.get("isic_id"), r.get("seg_filename"), r.get("annotator", "")
            if not sid or not sf or ann in ("ST", "MV") or "_ST_" in sf or "_MV_" in sf:
                continue
            groups.setdefault(sid, []).append((ann, sf))
    groups = {k: [sf for _, sf in sorted(v)][:5] for k, v in groups.items() if len(v) >= 2}
    if str(meta.get("split_note", "")).startswith("split aleatorio"):  # la misma partición que hizo prepare_ima
        all_ids = sorted(groups)
        perm = np.random.RandomState(int(meta.get("split_seed", 0))).permutation(len(all_ids))
        part = {"tr": [], "va": [], "te": []}
        for r_, i in enumerate(perm):
            part["tr" if r_ < 0.7 * len(all_ids) else ("va" if r_ < 0.8 * len(all_ids) else "te")].append(all_ids[i])
        ids, train_ids, how = part["te"], part["tr"] + part["va"], "la partición aleatoria de prepare_ima"
    else:
        if not files.get("test.csv"):
            raise RuntimeError("no pude bajar test.csv de IMA++ (Zenodo)")
        ids = [i for i in _ima_ids(files["test.csv"]) if i in groups]
        train_ids = [i for f in ("train.csv", "val.csv") if files.get(f) for i in _ima_ids(files[f]) if i in groups]
        how = "la partición oficial (test.csv)"
    if len(ids) != len(n_te):
        raise RuntimeError(f"{how} da {len(ids)} imágenes de prueba y ima.npz tiene {len(n_te)} (alguna imagen se "
                           "omitió al preparar los datos y no puedo saber cuál)")
    nr = np.array([len(groups[i]) for i in ids])
    if not np.array_equal(nr, n_te):
        raise RuntimeError("el número de anotadores por imagen no coincide con ima.npz")
    info = {}
    for f in ("img_metadata.csv", "seg_metadata.csv", "seg_metadata_multiannotator_subset.csv", "test.csv"):
        if files.get(f):
            for i, (pa, le) in _csv_patient_lesion(files[f]).items():
                op, ol = info.get(i, ("", ""))
                info[i] = (op or pa, ol or le)
    return dict(ids=ids, train_ids=train_ids, info=info, how=how)


def _groups_ima(npz, data_dir, raw_dir, log=print):
    """Paciente (y lesión) de cada imagen de prueba: de los metadatos de IMA++ en Zenodo y, para las que falten, del
    ISIC Archive (la misma API de donde salieron las imágenes). Además cuenta cuántas imágenes de prueba comparten
    paciente o lesión con entrenamiento o validación: la partición oficial se estratificó por número de anotadores y
    acuerdo entre ellos, no por paciente."""
    P = _ima_partition(npz, raw_dir, log)
    ids, train_ids, info, how = P["ids"], P["train_ids"], P["info"], P["how"]
    pid_csv = {i: v[0] for i, v in info.items() if v[0]}
    lid_csv = {i: v[1] for i, v in info.items() if v[1]}
    src = "metadatos de IMA++ (Zenodo)"
    falta = [i for i in ids if not info.get(i, ("", ""))[0]]
    if falta:
        log(f"   {len(falta)} de {len(ids)} imágenes sin paciente en los CSV; lo busco en el ISIC Archive...")
        with ThreadPoolExecutor(8) as ex:
            got = list(ex.map(_isic_patient_lesion, falta))
        for i, (pa, le) in zip(falta, got):
            op, ol = info.get(i, ("", ""))
            info[i] = (op or pa, ol or le)
        src += " y del ISIC Archive"
    pid = {i: info.get(i, ("", ""))[0] for i in ids}
    lid = {i: info.get(i, ("", ""))[1] for i in ids}
    n_np = sum(not pid[i] for i in ids)
    if n_np == len(ids):
        raise RuntimeError("ninguna imagen de prueba trae paciente (ni en Zenodo ni en el ISIC Archive)")
    les = [lid[i] or f"img:{i}" for i in ids]
    pat = [pid[i] or (f"les:{lid[i]}" if lid[i] else f"img:{i}") for i in ids]
    out = dict(source=src + ": patient_id y lesion_id (sin patient_id, la imagen cuenta por su lesión o por sí sola)",
               checked_images=int(len(ids)), sin_paciente=int(n_np), sin_lesion=int(sum(not lid[i] for i in ids)),
               particion=how)
    if train_ids and pid_csv:  # ¿la prueba comparte pacientes o lesiones con entrenamiento + validación?
        kp = dict(pid_csv, **{i: pid[i] for i in ids if pid[i]})
        kl = dict(lid_csv, **{i: lid[i] for i in ids if lid[i]})
        (sp, up), (sl, ul) = _overlap(ids, train_ids, kp), _overlap(ids, train_ids, kl)
        out.update(fuga=dict(n_test=len(ids), paciente=sp, sin_paciente=up, lesion=sl, sin_lesion=ul))
        log(f"   {sp} de {len(ids)} imágenes de prueba comparten paciente con entrenamiento o validación "
            f"({sl} comparten lesión)")
    return {"paciente": np.array(pat), "lesion": np.array(les)}, out


def ima_leak_flags(data_dir, raw_dir="/content/raw", npz=None, log=print, force=False):
    """(v2.5.1) Para cada imagen de prueba de IMA++, en el orden de ima.npz y de grupos_ima.npz: si su paciente o su
    lesión se conocen y si aparecen en alguna imagen de entrenamiento o validación.

    Los IDs de prueba son los de grupos_ima.npz (los mismos del análisis por grupos: metadatos de IMA++ y, para las
    que faltan, ISIC Archive); los de entrenamiento y validación salen de los CSV de IMA++, como en el conteo de la
    v2.5. Antes de usar nada comprueba que grupos_ima.npz y los CSV dicen lo mismo imagen por imagen. Guarda
    <data_dir>/fuga_ima.npz y lo reutiliza (force=True lo rehace)."""
    out = os.path.join(data_dir, "fuga_ima.npz")
    gp = groups_path(data_dir, "ima")
    if not os.path.exists(gp):
        raise RuntimeError(f"no encontré {gp} (los grupos de la celda 👥 de la v2.5)")
    with np.load(gp, allow_pickle=False) as z:
        gmeta = json.loads(str(z["meta"]))
        pat = np.asarray(z["te_paciente"]).astype(str)
        les = (np.asarray(z["te_lesion"]).astype(str) if "te_lesion" in z.files
               else np.array([f"img:{j}" for j in range(len(pat))]))
    if os.path.exists(out) and not force:
        with np.load(out, allow_pickle=False) as z:
            F = {k: np.asarray(z[k]) for k in z.files}
        F["meta"] = json.loads(str(F["meta"]))
        if len(F["comparte_paciente"]) == len(pat) and np.array_equal(F["paciente"].astype(str), pat):
            return F
        log("   fuga_ima.npz no corresponde a los grupos actuales; lo rehago.")
    P = _ima_partition(npz or os.path.join(data_dir, "ima.npz"), raw_dir, log)
    ids, train_ids, info = P["ids"], P["train_ids"], P["info"]
    if len(ids) != len(pat):
        raise RuntimeError(f"los CSV de IMA++ dan {len(ids)} imágenes de prueba y grupos_ima.npz tiene {len(pat)}")
    tiene_p = np.array([not (p.startswith("les:") or p.startswith("img:")) for p in pat])
    tiene_l = np.array([not x.startswith("img:") for x in les])
    pid_csv = {i: v[0] for i, v in info.items() if v[0]}
    lid_csv = {i: v[1] for i, v in info.items() if v[1]}
    # mismo orden: donde un CSV da el paciente o la lesión de una imagen de prueba, grupos_ima.npz debe decir lo mismo
    bad = [i for j, i in enumerate(ids) if (i in pid_csv and pat[j] != pid_csv[i]) or (i in lid_csv and les[j] != lid_csv[i])]
    if bad:
        raise RuntimeError(f"grupos_ima.npz no coincide con los CSV de IMA++ en {len(bad)} imágenes de prueba (p. ej. "
                           f"{bad[0]}); no sigo para no mezclar imágenes")
    tr_p = {pid_csv[i] for i in train_ids if i in pid_csv}
    tr_l = {lid_csv[i] for i in train_ids if i in lid_csv}
    comp_p = tiene_p & np.isin(pat, sorted(tr_p))
    comp_l = tiene_l & np.isin(les, sorted(tr_l))
    fg = gmeta.get("fuga") or {}
    meta = dict(n_test=int(len(ids)), n_train_val=int(len(train_ids)), paciente=int(comp_p.sum()),
                lesion=int(comp_l.sum()), alguno=int((comp_p | comp_l).sum()), sin_paciente=int((~tiene_p).sum()),
                sin_lesion=int((~tiene_l).sum()), train_con_paciente=int(sum(i in pid_csv for i in train_ids)),
                train_con_lesion=int(sum(i in lid_csv for i in train_ids)), particion=P["how"],
                v25=dict(paciente=fg.get("paciente"), lesion=fg.get("lesion")),
                coincide_v25=bool(fg.get("paciente") == int(comp_p.sum()) and fg.get("lesion") == int(comp_l.sum())),
                version=__version__, time=time.strftime("%Y-%m-%d %H:%M:%S"))
    _atomic_savez(out, ids=np.array(ids).astype(str), paciente=pat, lesion=les, tiene_paciente=tiene_p,
                  tiene_lesion=tiene_l, comparte_paciente=comp_p, comparte_lesion=comp_l, meta=np.array(json.dumps(meta)))
    log(f"   IMA++: {meta['paciente']} de {meta['n_test']} imágenes de prueba comparten paciente con entrenamiento o "
        f"validación, {meta['lesion']} comparten lesión ({meta['alguno']} alguno de los dos); {meta['sin_paciente']} "
        "no traen paciente." + ("" if meta["coincide_v25"] or not fg else
                                f" ⚠️ La v2.5 contó {fg.get('paciente')} y {fg.get('lesion')}."))
    with np.load(out, allow_pickle=False) as z:
        F = {k: np.asarray(z[k]) for k in z.files}
    F["meta"] = meta
    return F


def _groups_synth(npz, data_dir, raw_dir, log=print):
    with np.load(npz) as z:
        n = int(z["n_te"].shape[0])
    return {"sintetico": np.array([f"g{i // 4}" for i in range(n)])}, dict(
        source="grupos artificiales de 4 imágenes (solo para probar el código)")


_GROUPERS = {"lidc": _groups_lidc, "lidc_hpu": _groups_lidc_hpu, "ima": _groups_ima, "synth": _groups_synth}


def prepare_groups(names, data_dir, raw_dir="/content/raw", npz_paths=None, log=print):
    """(v2.5) Para cada dataset, el grupo (paciente o serie de TC) de cada imagen de prueba, en el orden del .npz ya
    procesado, en <data_dir>/grupos_<ds>.npz. Rehace la lista de la prueba con los archivos originales y comprueba que
    las imágenes coinciden con el .npz antes de guardar nada. Solo usa CPU. Si un dataset falla, avisa y sigue.
    Para REFUGE no tenemos identificadores de paciente: cada imagen cuenta como su propio grupo."""
    out = {}
    for ds in names:
        p = groups_path(data_dir, ds)
        g = load_groups(data_dir, ds)
        if g:
            log(f"✅ {ds}: grupos ya calculados ({g['n']} de nivel '{g['level']}' en {len(g['labels'])} imágenes de prueba)")
            out[ds] = p
            continue
        if ds not in _GROUPERS:
            log(f"ℹ️ {ds}: sin identificadores de paciente; cada imagen cuenta como su propio grupo.")
            continue
        npz = (npz_paths or {}).get(ds) or os.path.join(data_dir, f"{ds}.npz")
        if not os.path.exists(npz):
            log(f"ℹ️ {ds}: no encontré {npz}; sin grupos para este dataset.")
            continue
        t0 = time.time()
        try:
            levels, info = _GROUPERS[ds](npz, data_dir, raw_dir, log)
            meta = _save_groups(p, levels, info)
            det = ", ".join(f"{n} de nivel '{lv}'" for lv, n in meta["levels"].items())
            log(f"✅ {ds}: {det} en {meta['n_images']} imágenes de prueba; se usa '{meta['level']}' "
                f"({time.time() - t0:.0f} s)")
            out[ds] = p
        except Exception as e:  # noqa: BLE001
            log(f"⚠️ {ds}: no pude calcular los grupos ({e}). El análisis de este dataset se queda con el bootstrap "
                "por imagen.")
    return out


_BOOT_W = {}  # remuestreos de grupos por (número de grupos, n_boot, semilla): los mismos para todas las pruebas


def _boot_weights(G, n_boot, seed, stream=0):
    """Multiplicidad de cada uno de G elementos en n_boot remuestreos con reemplazo (multinomial). Mismos números
    aleatorios para todas las pruebas con el mismo G (como el bootstrap por imagen de paired_tests)."""
    key = (int(G), int(n_boot), int(seed), int(stream))
    if key not in _BOOT_W:
        rng = np.random.default_rng([int(seed), int(stream)])
        _BOOT_W[key] = rng.multinomial(G, np.full(G, 1.0 / G), size=n_boot).astype(np.float64)
    return _BOOT_W[key]


def _grouped_diff(rs_a, rs_b, key, labels, n_boot=2000, seed=0):
    """Δ = a − b por imagen (promedio de las semillas comunes). IC 95% por bootstrap de GRUPOS (se remuestrean
    grupos enteros, p. ej. todas las imágenes de un paciente), p de Wilcoxon sobre la media de Δ por grupo, e IC
    jerárquico que además remuestrea, por separado, las semillas de cada método (variación del entrenamiento)."""
    from scipy.stats import wilcoxon
    A, B = _perimage(rs_a, key), _perimage(rs_b, key)
    common = [s for s in sorted(set(A) & set(B)) if len(A[s]) == len(B[s])]
    if not common:
        return None
    n = len(A[common[0]])
    labels = np.asarray(labels).astype(str)
    if len(labels) < n:
        return None
    lab = labels[:n]  # (con max_test se evalúan solo las primeras n imágenes de prueba)
    a_s = np.stack([A[s] for s in common])
    b_s = np.stack([B[s] for s in common])
    ok = np.isfinite(a_s).all(0) & np.isfinite(b_s).all(0)
    if ok.sum() < 5:
        return None
    a_s, b_s, lab = a_s[:, ok], b_s[:, ok], lab[ok]
    d = a_s.mean(0) - b_s.mean(0)
    inv = np.unique(lab, return_inverse=True)[1].ravel()
    G = int(inv.max()) + 1
    cnt = np.bincount(inv, minlength=G).astype(np.float64)
    sd = np.bincount(inv, weights=d, minlength=G)
    W = _boot_weights(G, n_boot, seed)
    den = W @ cnt
    boots = (W @ sd) / den
    mc = sd / cnt
    try:
        p = float(wilcoxon(mc, zero_method="zsplit").pvalue) if G >= 5 and np.any(mc != 0) else 1.0
    except ValueError:
        p = 1.0
    ns = len(common)
    SA = np.stack([np.bincount(inv, weights=a_s[i], minlength=G) for i in range(ns)])
    SB = np.stack([np.bincount(inv, weights=b_s[i], minlength=G) for i in range(ns)])
    wa = _boot_weights(ns, n_boot, seed, 1) / ns  # semillas de cada método, remuestreadas por separado
    wb = _boot_weights(ns, n_boot, seed, 2) / ns
    bh = (W * (wa @ SA - wb @ SB)).sum(1) / den
    return dict(n_seeds=ns, seeds=common, n_images=int(len(d)), n_groups=G, diff=float(d.mean()),
                lo=float(np.percentile(boots, 2.5)), hi=float(np.percentile(boots, 97.5)), p=p,
                lo_h=float(np.percentile(bh, 2.5)), hi_h=float(np.percentile(bh, 97.5)))


GROUP_RIVALS = ("flowssn", "fm", "ssn", "prob_unet", "unet")  # las filas que se muestran (las de claims.md)


def grouped_tests(rows, groups, best_refs, mech=None, n_boot=2000, seed=0):
    """(v2.5) Las mismas pruebas pareadas de claims.md (el caminito con su k elegido contra cada configuración, en
    GED(100) y GED(16)) y las de los controles del mecanismo, con IC por grupos. Holm con las MISMAS familias que las
    pruebas por imagen: por dataset y métrica sobre todas las configuraciones de las tablas (principales) y por dataset
    sobre todos los controles (mecanismo). Así, lo único que cambia frente a claims.md es la unidad del remuestreo.
    Sin grupos para un dataset, cada imagen es su propio grupo: entonces solo cambia el IC jerárquico, que suma la
    variación entre semillas."""
    by = {}
    for r in rows:
        by.setdefault((r["dataset"], r["config"]), []).append(r)
    wanted = set(MAIN_ORDER + ABL_ORDER)
    out = []
    for ds in _ds_sorted({r["dataset"] for r in rows}):
        ref = (best_refs or {}).get(ds, REF)
        if (ds, ref) not in by:
            continue
        g = (groups or {}).get(ds)
        level = g["level"] if g else "imagen"
        for key in ("ged100", "ged16"):
            arr = _perimage(by[(ds, ref)], key)
            if not arr:
                continue
            labels = g["labels"] if g else np.arange(len(next(iter(arr.values())))).astype(str)
            block = []
            for (d2, c), rs in sorted(by.items()):
                if d2 != ds or c == ref or c not in wanted:
                    continue
                t = _grouped_diff(by[(ds, ref)], rs, key, labels, n_boot, seed)
                if t:
                    block.append(dict(t, dataset=ds, ref=ref, config=c, metric=key, family="principal", level=level))
            for x, q in zip(block, _holm(np.array([x["p"] for x in block])) if block else []):
                x["p_holm"] = float(q)
            out += block
        M = (mech or {}).get(ds)
        if M:
            arr = _perimage(by[(ds, ref)], "ged100")
            labels = g["labels"] if g else (np.arange(len(next(iter(arr.values())))).astype(str) if arr else None)
            block = []
            for t0 in M["tests"]:
                if labels is None or (ds, t0["ref"]) not in by or (ds, t0["config"]) not in by:
                    continue
                t = _grouped_diff(by[(ds, t0["ref"])], by[(ds, t0["config"])], "ged100", labels, n_boot, seed)
                if t:
                    block.append(dict(t, dataset=ds, ref=t0["ref"], config=t0["config"], control=t0["control"],
                                      k=t0["k"], k_ref=t0.get("k_ref"), kind=t0["kind"], metric="ged100",
                                      family="mecanismo", level=level, clase_img=t0.get("clase")))
            for x, q in zip(block, _holm(np.array([x["p"] for x in block])) if block else []):
                x["p_holm"] = float(q)
                x["clase"] = _mech_class(x)
            out += block
    return out


def grouped_md(gtests, tests_k, groups, outdir, T_sel=None, mech=None):
    """estadistica_grupos.md: IC por imagen (los de claims.md) junto a los IC por grupo y jerárquicos, y qué veredictos
    cambian. Devuelve el resumen para claims.md."""
    L = ["# Robustez: imágenes del mismo paciente o serie no son independientes (v2.5)\n",
         "Los IC de `claims.md` remuestrean imágenes como si fueran independientes, pero varios cortes o recortes salen "
         "del mismo paciente. Aquí se remuestrean **grupos enteros** (paciente o serie de TC; para REFUGE no tenemos "
         "identificadores de paciente y cada imagen es su propio grupo). La p es de Wilcoxon sobre la media de Δ en cada "
         "grupo, con Holm sobre las mismas familias que `claims.md` (por dataset y métrica) y `mecanismo.md` (por "
         "dataset). El **IC jerárquico** además remuestrea, por separado, las semillas de cada método: suma la "
         "variación del entrenamiento (con 3 semillas es una aproximación gruesa). Los veredictos usan las mismas "
         "reglas que `claims.md` y `mecanismo.md`.\n"]
    timg = {(t["dataset"], t["config"], t["metric"], t.get("ref")): t for t in tests_k}
    changes, seed_dep, notes, sizes = [], [], [], []
    for ds in _ds_sorted({t["dataset"] for t in gtests}):
        G = [t for t in gtests if t["dataset"] == ds]
        g = (groups or {}).get(ds)
        lv = G[0]["level"]
        n_g = max(t["n_groups"] for t in G)
        n_i = max(t["n_images"] for t in G)
        L.append(f"\n## {DS_NAMES.get(ds, ds)} · grupos: {GROUP_LEVEL_TXT.get(lv, lv)} · {n_g} grupos en {n_i} "
                 "imágenes de prueba\n")
        if lv != "imagen":
            sizes.append(f"{DS_NAMES.get(ds, ds)} {n_g} ({GROUP_LEVEL_TXT.get(lv, lv)}) en {n_i} imágenes")
        if g and g.get("meta", {}).get("source"):
            sp = g["meta"].get("sin_paciente")
            L.append(f"Fuente: {g['meta']['source']}."
                     + (f" {sp} imágenes sin paciente cuentan por su lesión o solas." if sp else "") + "\n")
        fg = (g or {}).get("meta", {}).get("fuga")
        if fg:
            txt = (f"**Partición:** {fg['paciente']} de {fg['n_test']} imágenes de prueba comparten paciente con "
                   "entrenamiento o validación" + (f" ({fg['lesion']} comparten lesión)" if "lesion" in fg else "")
                   + (f"; {fg['sin_paciente']} no traen paciente y no se pudieron revisar" if fg.get("sin_paciente")
                      else "") + ".")
            L.append(txt + (" Es una propiedad de la partición usada, no de este análisis: decirlo en Limitaciones.\n"
                            if fg["paciente"] else "\n"))
            if fg["paciente"]:
                notes.append(f"{DS_NAMES.get(ds, ds)}: {fg['paciente']} de {fg['n_test']} imágenes de prueba comparten "
                             "paciente con entrenamiento o validación (propiedad de la partición; va en Limitaciones).")
        if lv == "imagen":
            why = ("no tenemos identificadores de paciente" if ds == "refuge"
                   else "la celda 👥 no los calculó; revisa su mensaje")
            notes.append(f"{DS_NAMES.get(ds, ds)}: sin grupos ({why}); el IC por grupo es el mismo bootstrap por imagen "
                         "y solo el jerárquico agrega la variación entre semillas.")
        show = list(GROUP_RIVALS) + [c for (d2, _), c in sorted((T_sel or {}).items()) if d2 == ds]
        P = sorted([t for t in G if t["family"] == "principal" and t["config"] in show],
                   key=lambda t: (show.index(t["config"]), t["metric"] != "ged100"))
        if P:
            L += ["| Caminito contra | Métrica | Δ | IC 95% por imagen → veredicto | IC 95% por grupo | p(Holm) por "
                  "grupo | Veredicto por grupo | IC jerárquico (grupos + semillas) |", "|---|---|---|---|---|---|---|---|"]
            for t in P:
                ti = timg.get((ds, t["config"], t["metric"], t["ref"]))
                vi = _verdict(ti) if ti else "–"
                vg = _verdict(t)
                ci_i = f"[{ti['lo']:+.4f}, {ti['hi']:+.4f}] → {vi}" if ti else "–"
                L.append(f"| {label(t['config'])} | GED {t['metric'][3:]} | {t['diff']:+.4f} | {ci_i} | "
                         f"[{t['lo']:+.4f}, {t['hi']:+.4f}] | {t['p_holm']:.2g} | {vg} | "
                         f"[{t['lo_h']:+.4f}, {t['hi_h']:+.4f}] |")
                if ti and vi != vg and lv != "imagen":  # sin grupos solo cambiaría el azar del bootstrap
                    changes.append(f"{DS_NAMES.get(ds, ds)}, vs {label(t['config'])}, GED {t['metric'][3:]}: "
                                   f"{vi} → {vg} al agrupar")
                if (t["hi"] < 0 <= t["hi_h"]) or (t["lo"] > 0 >= t["lo_h"]):
                    seed_dep.append(f"{DS_NAMES.get(ds, ds)}, vs {label(t['config'])}, GED {t['metric'][3:]}")
        Mt = [t for t in G if t["family"] == "mecanismo"]
        if Mt:
            kstar = ((mech or {}).get(ds) or {}).get("kstar")
            L += ["\n**Controles del mecanismo** (Δ = caminito − control en GED 100):\n",
                  "| Control | k (control) | Comparación | Δ | Clase por imagen | IC 95% por grupo | p(Holm) por grupo | "
                  "Clase por grupo | IC jerárquico |", "|---|---|---|---|---|---|---|---|---|"]
            for t in Mt:
                ci = _CLS_TXT.get(t.get("clase_img"), t.get("clase_img") or "–")
                cg = _CLS_TXT.get(t["clase"], t["clase"])
                star = " ★" if t["kind"] == "mismos pasos" and t.get("k") == kstar else ""
                L.append(f"| {label(t['control'])} | {t['k']}{star} | {t['kind']} | {t['diff']:+.4f} | {ci} | "
                         f"[{t['lo']:+.4f}, {t['hi']:+.4f}] | {t['p_holm']:.2g} | {cg} | "
                         f"[{t['lo_h']:+.4f}, {t['hi_h']:+.4f}] |")
                if (t.get("clase_img") and t["clase_img"] != t["clase"] and t["kind"] == "mismos pasos"
                        and t.get("k") == kstar and lv != "imagen"):
                    changes.append(f"{DS_NAMES.get(ds, ds)}, control {label(t['control'])} (k={t['k']}): {ci} → {cg} "
                                   "al agrupar")
            if kstar:
                L.append(f"\n★ = el k elegido en validación para el caminito (k={kstar}); la regla del mecanismo se "
                         "aplica a esas filas.")
    if sizes:
        summary = [f"- Grupos: {'; '.join(sizes)}."]
        summary += ([f"- Cambia al agrupar: {c}." for c in changes] if changes else
                    ["- Ningún veredicto de `claims.md` ni de los controles (con el k elegido) cambia al remuestrear "
                     "por paciente o serie."])
    else:
        summary = ["- Todavía no hay grupos de paciente o serie (celda 👥): aquí solo cuenta el IC jerárquico, que suma "
                   "la variación entre semillas."]
    if seed_dep:
        summary.append("- Diferencias que dejan de ser claras al sumar la variación entre semillas (el IC jerárquico "
                       "cruza 0): " + "; ".join(seed_dep) + ".")
    summary += [f"- {x}" for x in notes]
    L += ["\n## Resumen\n"] + summary
    with open(os.path.join(outdir, "estadistica_grupos.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    return summary


def _verdict(t):
    sup = t["hi"] < 0 and t["p_holm"] < 0.05
    worse = t["lo"] > 0 and t["p_holm"] < 0.05
    if sup:
        return "✅ mejor (significativo)"
    if t["hi"] < NONINF_MARGIN and not worse:
        return "✅ no inferior"
    return "❌ peor (significativo)" if worse else "➖ no concluyente"


# ---------------------------------------------------------------- sensibilidad de IMA++ al traslape de pacientes (v2.5.1)
SENS_RULE_DATE = "19 de noviembre de 2026"
SENS_RULE = ("La ventaja del caminito sobre Flow-SSN en GED(100) en IMA++ se considera robusta al traslape conocido "
             "de pacientes si, sin las imágenes de prueba que comparten paciente con entrenamiento o validación, el "
             "veredicto por paciente sigue siendo «mejor (significativo)»: IC 95% por paciente por debajo de 0 y "
             "p(Holm) < 0.05, la misma regla de claims.md. El IC con semillas se reporta aparte, como en la v2.5. Los "
             "otros subconjuntos son descriptivos; el de imágenes verificadas tiene poca potencia y no decide.")
SENS_SUBSETS = (  # (clave, nombre, qué quita)
    ("todas", "Todas", "nada: reproduce estadistica_grupos.md"),
    ("sin_paciente", "Sin paciente compartido", "las que comparten paciente con entrenamiento o validación"),
    ("sin_paciente_lesion", "Sin paciente ni lesión compartidos", "además, las que comparten lesión"),
    ("verificadas", "Solo verificadas sin traslape", "además, las que no traen paciente (no se pueden revisar)"),
)


def ima_sensitivity(root, data_dir, raw_dir="/content/raw", n_boot=2000, seed=0, log=print):
    """(v2.5.1, solo CPU; no entrena ni evalúa nada) Repite en IMA++ las comparaciones de claims.md,
    estadistica_grupos.md y mecanismo.md sin las imágenes de prueba cuyo paciente (o lesión) también está en
    entrenamiento o validación. Mismas pruebas, mismas familias de Holm y mismas reglas: solo cambia qué imágenes de
    prueba entran. Escribe <root>/analisis/sensibilidad_ima.md y .json y devuelve los resultados."""
    ds = "ima"
    if not os.path.exists(groups_path(data_dir, ds)):
        log("No encontré grupos_ima.npz: lo calculo ahora (baja unos CSV de IMA++ de Zenodo)...")
        prepare_groups([ds], data_dir, raw_dir=raw_dir, log=log)
    F = ima_leak_flags(data_dir, raw_dir, log=log)
    rows = collect(root, datasets=[ds])
    if not rows:
        raise RuntimeError(f"no encontré corridas de IMA++ en {os.path.join(root, 'runs', ds)}")
    g = load_groups(data_dir, ds)
    if g is None or len(g["labels"]) != len(F["comparte_paciente"]):
        raise RuntimeError("grupos_ima.npz y fuga_ima.npz no tienen las mismas imágenes de prueba")
    agg = aggregate(rows)
    best_refs = best_k_refs(rows)
    ref = best_refs.get(ds, REF)
    T_sel = best_T_refs(rows)[0]
    cp, cl = F["comparte_paciente"].astype(bool), F["comparte_lesion"].astype(bool)
    tp = F["tiene_paciente"].astype(bool)
    masks = {"todas": np.ones(len(cp), bool), "sin_paciente": ~cp, "sin_paciente_lesion": ~(cp | cl),
             "verificadas": tp & ~cp & ~cl}
    n_eval = max((len(v) for v in _perimage([r for r in rows if r["config"] == ref], "ged100").values()), default=0)
    out = dict(ref=ref, kstar=_split_k(ref)[1], T_sel={m_: c for (d, m_), c in T_sel.items() if d == ds},
               n_test=int(len(cp)), n_eval=int(n_eval), fuga=F["meta"], subsets=[])
    for key, name, quita in SENS_SUBSETS:
        m = masks[key]
        t0 = time.time()
        with _masked(ds, m):
            tests = paired_tests(rows, metrics=["ged100", "ged16"], n_boot=n_boot, seed=seed, ref_by_ds={ds: ref})
            mech = mechanism(rows, agg, best_refs, n_boot=n_boot, seed=seed)
            gt = grouped_tests(rows, {ds: dict(g, labels=np.asarray(g["labels"])[m])}, best_refs, mech,
                               n_boot=n_boot, seed=seed)
        mi = (mech.get(ds) or {}).get("tests", [])
        n_img = int(m[:n_eval].sum())
        n_grp = int(len(np.unique(np.asarray(g["labels"])[:n_eval][m[:n_eval]])))
        out["subsets"].append(dict(key=key, name=name, quita=quita, n_images=n_img, n_groups=n_grp,
                                   tests=tests, mech=mi, gtests=gt))
        log(f"   {name}: {n_img} imágenes de {n_grp} pacientes ({time.time() - t0:.0f} s)")
    outdir = os.path.join(root, "analisis")
    os.makedirs(outdir, exist_ok=True)
    out["v25"] = _sens_check_v25(out, os.path.join(outdir, "pruebas_grupos.json"), ds)
    if out["v25"]:
        log(("✅ " if out["v25"]["ok"] else "⚠️ ") + out["v25"]["txt"])
    out["lectura"] = _sens_md(out, os.path.join(outdir, "sensibilidad_ima.md"))
    _atomic_json(out, os.path.join(outdir, "sensibilidad_ima.json"))
    log(f"Listo: {os.path.join(outdir, 'sensibilidad_ima.md')}")
    return out


def _sens_check_v25(R, path, ds="ima"):
    """El subconjunto «todas» debe dar exactamente lo mismo que el análisis por grupos de la v2.5
    (pruebas_grupos.json): mismas pruebas, mismos remuestreos. None si ese archivo no está."""
    if not os.path.exists(path):
        return None
    try:
        with open(path) as f:
            old = [t for t in json.load(f) if t.get("dataset") == ds]
    except Exception as e:  # noqa: BLE001
        return dict(ok=False, n=0, txt=f"no pude leer {os.path.basename(path)} para comparar ({e!r})")
    S = next((S for S in R["subsets"] if S["key"] == "todas"), None)
    if not S or not old:
        return None

    def key(t):
        return (t["family"], t["config"], t["metric"], t.get("control"), t.get("kind"), t.get("k"))
    new = {key(t): t for t in S["gtests"]}
    n_eq, bad = 0, []
    for t in old:
        u = new.get(key(t))
        if u is None:
            bad.append(f"{t['config']} ({t['metric']}) no está")
            continue
        if all(abs(float(t[k]) - float(u[k])) < 1e-9 for k in ("diff", "lo", "hi", "p_holm", "lo_h", "hi_h")):
            n_eq += 1
        else:
            bad.append(f"{t['config']} ({t['metric']})")
    if bad:
        return dict(ok=False, n=n_eq, txt=f"«Todas» no reproduce pruebas_grupos.json de la v2.5 en {len(bad)} de "
                    f"{len(old)} pruebas de IMA++ (p. ej. {bad[0]}): revisa que sean las mismas corridas y grupos.")
    return dict(ok=True, n=n_eq, txt=f"«Todas» reproduce exactamente las {n_eq} pruebas de IMA++ de "
                "estadistica_grupos.md (v2.5): mismas corridas, mismos grupos y mismos remuestreos.")


def _sens_rows(S, ref, T_cfgs):
    """Filas que se muestran para un subconjunto: {(config, métrica): (prueba por imagen, prueba por grupo)}."""
    ti = {(t["config"], t["metric"]): t for t in S["tests"] if t["ref"] == ref}
    tg = {(t["config"], t["metric"]): t for t in S["gtests"] if t["family"] == "principal"}
    show = [(c, "ged100") for c in GROUP_RIVALS] + [(c, "ged16") for c in T_cfgs if c not in GROUP_RIVALS]
    return [(c, k, ti.get((c, k)), tg.get((c, k))) for c, k in show if (c, k) in ti or (c, k) in tg]


def _sens_mech(S, kstar):
    """Controles del mecanismo con el k elegido (mismos pasos) y a igual cómputo: [(control, tipo, k, imagen, grupo)]."""
    tg = {(t["control"], t["kind"], t["k"]): t for t in S["gtests"] if t["family"] == "mecanismo"}
    sel = [t for t in S["mech"] if (t["kind"] == "mismos pasos" and t["k"] == kstar) or t["kind"] == "mismo cómputo"]
    return [(t["control"], t["kind"], t["k"], t, tg.get((t["control"], t["kind"], t["k"]))) for t in sel]


def _ci(t, h=False):
    if not t:
        return "–"
    lo, hi = (t["lo_h"], t["hi_h"]) if h else (t["lo"], t["hi"])
    return f"[{lo:+.4f}, {hi:+.4f}]"


def _sens_md(R, path):
    """sensibilidad_ima.md. Devuelve las líneas de la lectura."""
    fm = R["fuga"]
    by = {S["key"]: S for S in R["subsets"]}
    T_cfgs = list(R["T_sel"].values())
    L = ["# IMA++: ¿cambian los resultados sin las imágenes de prueba de pacientes que también están en "
         "entrenamiento? (v2.5.1)\n",
         "La partición oficial de IMA++ se estratificó por número de anotadores y acuerdo entre ellos, no por paciente. "
         "Aquí se repiten las comparaciones de `claims.md`, `estadistica_grupos.md` y `mecanismo.md` para IMA++ "
         "quitando imágenes de prueba. Mismas pruebas (bootstrap por imagen y Wilcoxon; bootstrap por paciente y "
         "Wilcoxon sobre las medias por paciente; IC jerárquico con semillas), mismas familias de Holm y mismas reglas: "
         "solo cambia qué imágenes de prueba entran. Caminito con su k elegido en validación "
         f"(k = {R['kstar']}). No se reentrena ni se re-evalúa nada.\n",
         f"**Traslape** ({fm['particion']}; los IDs de prueba son los de `grupos_ima.npz`, y los de entrenamiento y "
         "validación salen de los CSV de IMA++):\n",
         f"- {fm['paciente']} de {fm['n_test']} imágenes de prueba comparten paciente con alguna de las "
         f"{fm['n_train_val']} de entrenamiento o validación; {fm['lesion']} comparten lesión; {fm['alguno']} alguno "
         "de los dos.",
         f"- {fm['sin_paciente']} imágenes de prueba no traen paciente y no se pueden revisar; de entrenamiento y "
         f"validación, {fm['train_con_paciente']} de {fm['n_train_val']} traen paciente.",
         "- " + ("Coincide con el conteo de la v2.5." if fm.get("coincide_v25") else
                 f"⚠️ La v2.5 contó {fm['v25'].get('paciente')} (paciente) y {fm['v25'].get('lesion')} (lesión)."),
         f"\n**Regla fijada antes de correr ({SENS_RULE_DATE}):** {SENS_RULE}\n"]
    if R["n_eval"] and R["n_eval"] < R["n_test"]:
        L.append(f"⚠️ Las corridas evaluaron solo las primeras {R['n_eval']} de {R['n_test']} imágenes de prueba.\n")
    if R.get("v25"):
        L.append(("✅ " if R["v25"]["ok"] else "⚠️ ") + R["v25"]["txt"] + "\n")
    L += ["## Subconjuntos\n", "| Subconjunto | Imágenes | Pacientes (grupos) | Qué quita |", "|---|---|---|---|"]
    for S in R["subsets"]:
        L.append(f"| {S['name']} | {S['n_images']} | {S['n_groups']} | {S['quita']} |")
    L += ["\n## Caminito contra cada rival, por subconjunto\n",
          "Δ = caminito − rival (negativo favorece al caminito). Veredictos con las reglas de `claims.md`.\n",
          "| Rival | Subconjunto | Δ | IC 95% por imagen | p(Holm) por imagen → veredicto | IC 95% por paciente | "
          "p(Holm) por paciente → veredicto | IC paciente + semillas |", "|---|---|---|---|---|---|---|---|"]
    rivals = []
    for S in R["subsets"]:
        for c, k, ti, tg in _sens_rows(S, R["ref"], T_cfgs):
            if (c, k) not in rivals:
                rivals.append((c, k))
    for c, k in rivals:
        for S in R["subsets"]:
            hit = next(((ti, tg) for c2, k2, ti, tg in _sens_rows(S, R["ref"], T_cfgs) if (c2, k2) == (c, k)), None)
            if not hit:
                continue
            ti, tg = hit
            t = tg or ti
            nm = label(c) + ("" if k == "ged100" else f", GED({k[3:]})")
            L.append(f"| {nm} | {S['name']} | {t['diff']:+.4f} | {_ci(ti)} | "
                     + (f"{ti['p_holm']:.2g} → {_verdict(ti)}" if ti else "–") + f" | {_ci(tg)} | "
                     + (f"{tg['p_holm']:.2g} → {_verdict(tg)}" if tg else "–") + f" | {_ci(tg, True)} |")
    L += ["\n## Controles del mecanismo (cabeza compartida sobre d0, tipo DDP)\n",
          "Δ = caminito − control (negativo favorece al caminito). Clases con la regla de `mecanismo.md` (misma calidad "
          "si todo el IC cae en ±0.005).\n",
          "| Comparación | Subconjunto | Δ | IC 95% por imagen | p(Holm) por imagen → clase | IC 95% por paciente | "
          "p(Holm) por paciente → clase | IC paciente + semillas |", "|---|---|---|---|---|---|---|---|"]
    mrows = []
    for S in R["subsets"]:
        for ctl, kind, k, ti, tg in _sens_mech(S, R["kstar"]):
            mrows.append(((ctl, kind, k), S, ti, tg))
    for key in dict.fromkeys(x[0] for x in mrows):
        for (k2, S, ti, tg) in [x for x in mrows if x[0] == key]:
            ctl, kind, k = key
            ci_txt = _CLS_TXT.get(ti.get("clase"), ti.get("clase") or "–")
            cg_txt = _CLS_TXT.get(tg["clase"], tg["clase"]) if tg else "–"
            L.append(f"| {label(ctl)}, {kind} (k = {k}) | {S['name']} | {ti['diff']:+.4f} | {_ci(ti)} | "
                     f"{ti['p_holm']:.2g} → {ci_txt} | {_ci(tg)} | " + (f"{tg['p_holm']:.2g} → {cg_txt}" if tg else "–")
                     + f" | {_ci(tg, True)} |")
    lect = _sens_reading(R, by, T_cfgs)
    L += ["\n## Lectura\n"] + lect
    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")
    return lect


def _sens_reading(R, by, T_cfgs):
    def flow(key):
        S = by.get(key)
        if not S:
            return None, None
        r = next(((ti, tg) for c, k, ti, tg in _sens_rows(S, R["ref"], T_cfgs) if c == "flowssn" and k == "ged100"),
                 (None, None))
        return r
    lect = []
    _, g_all = flow("todas")
    ti, tg = flow("sin_paciente")
    S = by.get("sin_paciente")
    if tg:
        v = _verdict(tg)
        base = (f"sin las {R['fuga']['paciente']} imágenes que comparten paciente ({S['n_images']} imágenes, "
                f"{S['n_groups']} pacientes), Δ (caminito − Flow-SSN) en GED(100) = {tg['diff']:+.4f}, IC por paciente "
                f"{_ci(tg)}, p(Holm) = {tg['p_holm']:.2g} → {v}")
        ref_txt = (f" (con todas: {g_all['diff']:+.4f}, IC por paciente {_ci(g_all)})" if g_all else "")
        if v.startswith("✅ mejor"):
            lect.append(f"- ✅ **La ventaja sobre Flow-SSN se mantiene** según la regla: {base}{ref_txt}.")
            lect.append(f"  - Con semillas: {_ci(tg, True)} → " + ("también por debajo de 0." if tg["hi_h"] < 0 else
                        "cruza 0, como pasaba o no con todas las imágenes: decirlo igual que en la v2.5."))
        else:
            lect.append(f"- ❌ **La ventaja sobre Flow-SSN no se mantiene** según la regla: {base}{ref_txt}. En el "
                        "manuscrito ya no se puede llamar robusta: decir que en IMA++ puede depender de los pacientes "
                        "compartidos entre prueba y entrenamiento.")
    else:
        lect.append("- ⚠️ No pude calcular la comparación contra Flow-SSN sin las imágenes compartidas.")
    ti2, tg2 = flow("verificadas")
    S2 = by.get("verificadas")
    if tg2 and S2:
        lect.append(f"- Solo con las {S2['n_images']} imágenes verificadas sin traslape ({S2['n_groups']} pacientes): "
                    f"Δ = {tg2['diff']:+.4f}, IC por paciente {_ci(tg2)}, con semillas {_ci(tg2, True)}. Descriptivo: "
                    "con menos imágenes el IC es más ancho y no decide.")
    elif S2:
        lect.append(f"- Solo verificadas sin traslape: {S2['n_images']} imágenes, muy pocas para probar algo.")
    if R.get("v25") and not R["v25"]["ok"]:
        lect.append(f"- ⚠️ {R['v25']['txt']}")
    changes = []
    base = {(c, k): (ti, tg) for c, k, ti, tg in _sens_rows(by["todas"], R["ref"], T_cfgs)} if "todas" in by else {}
    for S in R["subsets"]:
        if S["key"] in ("todas", "verificadas"):
            continue
        for c, k, ti, tg in _sens_rows(S, R["ref"], T_cfgs):
            b = base.get((c, k))
            if b and b[1] and tg and _verdict(b[1]) != _verdict(tg):
                changes.append(f"{label(c)}{'' if k == 'ged100' else ', GED(' + k[3:] + ')'} ({S['name'].lower()}): "
                               f"{_verdict(b[1])} → {_verdict(tg)}")
        bm = {(x[0], x[1], x[2]): x[4] for x in _sens_mech(by["todas"], R["kstar"])} if "todas" in by else {}
        for ctl, kind, k, ti, tg in _sens_mech(S, R["kstar"]):
            b = bm.get((ctl, kind, k))
            if b and tg and b["clase"] != tg["clase"]:
                changes.append(f"{label(ctl)}, {kind} ({S['name'].lower()}): {_CLS_TXT.get(b['clase'], b['clase'])} → "
                               f"{_CLS_TXT.get(tg['clase'], tg['clase'])}")
    lect.append("- Cambios de veredicto por paciente frente a todas las imágenes: " + ("; ".join(changes) + "."
                                                                                   if changes else "ninguno."))
    return lect


def _claims_block(ds, ref, agg, tests, full=True):
    lines = []
    ours = agg.get((ds, ref))
    if not ours:
        return lines
    tmap_ = {(t["dataset"], t["config"], t["metric"]): t for t in tests if t.get("ref", REF) == ref}
    key = "ged100" if _num(ours.get("ged100")) else "ged16"
    mains = [a for (d2, c), a in agg.items() if d2 == ds and a["tag"] == "" and c != ref and c in CORE]
    lines.append(f"- GED({key[3:]}) de {_lab(ours)}: **{_fmt(ours, key, 4)}**, con {_fmt_cost(ours['gmacs100'])} "
                 f"GMACs por imagen para 100 muestras ({_fmt_cost((ours['macs_extra'] or 0) / 1e9)} por muestra extra).")
    ranked = sorted([a for a in mains + [ours] if _num(a.get(key))], key=lambda a: a[key])
    pos = [a["config"] for a in ranked].index(ref) + 1 if ours in ranked else None
    lines.append(f"- Posición por GED entre {len(ranked)} métodos entrenados: **{pos}**."
                 + (f" Mejor: {_lab(ranked[0])} ({ranked[0][key]:.4f})." if ranked else ""))
    for c in ("fm", "flowssn", "ssn", "prob_unet", "unet"):
        a, t = agg.get((ds, c)), tmap_.get((ds, c, key))
        if not a or not t:
            continue
        ratio = a["gmacs100"] / ours["gmacs100"] if _num(a["gmacs100"]) and ours["gmacs100"] else float("nan")
        cost = (f"; el otro cuesta **{ratio:.1f}×** lo nuestro" if _num(ratio) and ratio >= 1
                else f"; el otro cuesta {ratio:.2f}× (más barato)" if _num(ratio) else "")
        vd = _verdict(t)
        sens = ""
        if vd == "✅ no inferior":  # ¿se sostiene con un margen más estricto?
            ms = [m for m in NONINF_STRICT if t["hi"] < m]
            sens = (f" (también con margen {' y '.join(str(m) for m in ms)})" if ms
                    else f" (solo con el margen de {NONINF_MARGIN})")
        lines.append(f"- vs {_lab(a)}: ΔGED = {t['diff']:+.4f} [{t['lo']:+.4f}, {t['hi']:+.4f}], p(Holm) = "
                     f"{t['p_holm']:.2g} → {vd}{sens}{cost}.")
    rivals = [a for a in mains if not a["config"].startswith("cam")]  # nuestro método contra los rivales
    pts = [(a["gmacs100"], a[key], a) for a in rivals + [ours] if _num(a.get("gmacs100")) and _num(a.get(key))]
    front = [a for g, v, a in pts if not any((g2 <= g and v2 <= v) and (g2 < g or v2 < v) for g2, v2, _ in pts)]
    lines.append(f"- Frente de Pareto (GED vs. costo con 100 muestras, contra los rivales): "
                 f"{', '.join(_lab(a) for a in front)} → "
                 + ("✅ está en el frente." if ours in front else "❌ NO está en el frente."))
    if not full:
        return lines
    loc = agg.get((ds, "cam_dec_local"))
    if loc:
        t = tmap_.get((ds, "cam_dec_local", key))
        mem = (f"memoria de activaciones por paso {loc['act_mb']:.0f} MB vs {ours['act_mb']:.0f} MB "
               f"({100 * (1 - loc['act_mb'] / ours['act_mb']):.0f}% menos; pico total {loc['peak_mb']:.0f} vs "
               f"{ours['peak_mb']:.0f} MB)"
               if _num(loc.get("act_mb")) and _num(ours.get("act_mb")) and ours["act_mb"] > 0
               else "memoria no medida (sin GPU)")
        if t:
            lines.append(f"- Entrenamiento local: ΔGED (global − local) = {t['diff']:+.4f} [{t['lo']:+.4f}, "
                         f"{t['hi']:+.4f}]; {mem}.")
    if ours.get("anytime"):
        lines.append("- Anytime (Dice de la máscara estimada tras cada cabeza): "
                     + ", ".join(f"{v:.3f}" for v in ours["anytime"]) + ".")
    return lines


SOTA_PUBLISHED = {  # (método, valor) tal como aparecen publicados (Flow-SSN, ICCV 2025, tablas 1, 2 y 7). Los
    # marcados con † vienen de la tabla 1 de NADS (arXiv 2606.21061, preprint de jun. 2026), que los toma del artículo
    # de GMM_NF y sigue su protocolo; NADS no tiene revisión por pares.
    "lidc": {"ged16": [("NADS (preprint)", 0.172), ("GMM_NF†", 0.196), ("Flow-SSN T=250", 0.207),
                       ("Flow-SSN T=50", 0.210), ("CCDM", 0.212), ("MoSE", 0.218), ("P²SAM", 0.218), ("CIMD", 0.234),
                       ("Prob. U-Net", 0.287)],
             "ged100": [("NADS (preprint)", 0.164), ("Flow-SSN T=50", 0.182), ("CCDM†", 0.183), ("GMM_NF†", 0.184),
                        ("MoSE", 0.189), ("JProbUNet", 0.206), ("P²SAM", 0.216), ("PHiSeg", 0.225), ("SSN", 0.225),
                        ("Prob. U-Net", 0.252), ("U-Net", 0.676)]},
    "refuge": {"ged16": [("Flow-SSN continuo", 0.112), ("Flow-SSN IAF", 0.116)],
               "ged100": [("Flow-SSN continuo", 0.089), ("Flow-SSN IAF", 0.089)]},
}


def _sota_lines(ds, agg):
    ref = SOTA_PUBLISHED.get("lidc" if ds == "lidc_hpu" else ds)
    if not ref:
        return [f"- Sin resultados publicados de segmentación estocástica para {DS_NAMES.get(ds, ds)}: estos serían "
                "los primeros."]
    lines = []
    for key in ("ged16", "ged100"):
        pub = ", ".join(f"{n} {v:.3f}" for n, v in ref[key])
        ours = {c: agg.get((ds, c)) for c in (REF, "flowssn", "fm")}
        mine = ", ".join(f"{_lab(a)} {a[key]:.3f}" for a in ours.values() if a and _num(a.get(key)))
        lines.append(f"- Publicado, GED({key[3:]}): {pub}. Aquí: {mine or '—'}.")
    fs_ = agg.get((ds, "flowssn"))
    pub = next((v for n, v in ref["ged100"] if n.startswith("Flow-SSN")), None)
    if fs_ and _num(fs_.get("ged100")) and pub is not None:
        gap = fs_["ged100"] - pub
        lines.append(f"- Control de la reimplementación: nuestro Flow-SSN da GED(100) {fs_['ged100']:.3f} vs "
                     f"{pub:.3f} publicado (diferencia {gap:+.3f}). "
                     + ("Están cerca: el protocolo es comparable." if abs(gap) < 0.03 else
                        "La brecha viene sobre todo del presupuesto: aquí todos entrenan las mismas iteraciones "
                        "(el artículo entrena ≈1000 épocas) y con otro tronco/recorte; afecta a todos los métodos "
                        "por igual, así que la comparación justa es la interna."))
    if ds == "lidc_hpu":
        lines.append("- Ojo: `lidc_hpu` es otra versión de LIDC; los números publicados no son comparables.")
    return lines


def claims(agg, tests, outdir, best_refs=None, tests_best=None, mech=None, budget_lines=None, scheme_lines=None,
           T_lines=None, group_lines=None):
    """Veredicto automático de cada claim candidato del paper, con los números que lo sostienen."""
    lines = ["# ¿Qué claims sostienen los datos?\n",
             f"Generado automáticamente. Margen de no inferioridad en GED: {NONINF_MARGIN}. "
             "Un claim se marca ✅ solo si se cumple en el dataset correspondiente con la prueba indicada.\n"]
    for ds in _ds_sorted({a["dataset"] for a in agg.values()}):
        ours = agg.get((ds, REF))
        if not ours:
            continue
        lines.append(f"\n## {DS_NAMES.get(ds, ds)} (semillas del caminito: {ours['n']})\n")
        lines += _claims_block(ds, REF, agg, tests)
        lines.append("\n**Contra lo publicado** (protocolos no idénticos; sirve de orientación, no como prueba):\n")
        lines += _sota_lines(ds, agg)
        b = (best_refs or {}).get(ds)
        if b and b != REF and (ds, b) in agg:
            lines.append(f"\n**Con el número de subpasos elegido en validación** ({_lab(agg[(ds, b)])}; se elige "
                         "con el GED de validación, sin mirar la prueba):\n")
            lines += _claims_block(ds, b, agg, tests_best or [], full=False)
    lines.append("\n**Cómo usar esto en el paper:** solo afirma lo que aparece con ✅ en todos los datasets (o acota el "
                 "claim al dataset donde se cumple). Los ➖ necesitan más semillas o no son una diferencia real.")
    if T_lines:
        lines.append("\n# Rivales con su número de pasos elegido en validación (v2.5)\n")
        lines.append("FM y Flow-SSN con el T de menor GED de validación (la misma regla que la k del caminito), contra "
                     "el caminito con su k elegido:\n")
        lines += T_lines
        lines.append("\nTablas de validación por T y todas las pruebas: `pasos_baselines.md`.")
    if group_lines:
        lines.append("\n# Robustez: bootstrap por paciente o serie (v2.5)\n")
        lines += group_lines
        lines.append("\nDetalle (IC por imagen, por grupo y jerárquico): `estadistica_grupos.md`.")
    if mech:
        lines.append("\n# Controles del mecanismo (¿importa que el tiempo vaya con la profundidad?)\n")
        lines += mechanism_summary(mech, agg)
        lines.append("\nDetalle completo (todas las k, a igual cómputo, tablas): `mecanismo.md`.")
    if budget_lines:
        lines.append("\n# Control de convergencia (el doble de iteraciones)\n")
        lines += budget_lines
        lines.append("\nDetalle: `presupuesto.md`.")
    if scheme_lines:
        lines.append("\n# Análisis secundario, no pre-registrado: entrenamiento (global o local) elegido con validación\n")
        lines += scheme_lines
        lines.append("\nRegla y tablas de validación: `secundario_entrenamiento.md`.")
    with open(os.path.join(outdir, "claims.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    return "\n".join(lines)


# ---------------------------------------------------------------- controles del mecanismo (v2.4)
def _pair_diff(rs_a, rs_b, key, n_boot=2000, seed=0):
    """Δ = a − b por imagen (promediando las semillas comunes): media, IC 95% por bootstrap y p de Wilcoxon."""
    from scipy.stats import wilcoxon
    A, B = _perimage(rs_a, key), _perimage(rs_b, key)
    common = [s for s in sorted(set(A) & set(B)) if len(A[s]) == len(B[s])]
    if not common:
        return None
    a = np.mean([A[s] for s in common], 0)
    b = np.mean([B[s] for s in common], 0)
    ok = np.isfinite(a) & np.isfinite(b)
    d = a[ok] - b[ok]
    if len(d) < 5:
        return None
    boots = d[np.random.default_rng(seed).integers(0, len(d), (n_boot, len(d)))].mean(1)
    try:
        p = float(wilcoxon(d, zero_method="zsplit").pvalue) if np.any(d != 0) else 1.0
    except ValueError:
        p = 1.0
    return dict(n_seeds=len(common), seeds=common, n_images=int(ok.sum()), ours=float(a[ok].mean()),
                other=float(b[ok].mean()), diff=float(d.mean()), lo=float(np.percentile(boots, 2.5)),
                hi=float(np.percentile(boots, 97.5)), p=p)


def _mech_class(t):
    """Regla fijada ANTES de ver los controles (Δ = nuestro − control en GED(100); negativo favorece al nuestro):
    misma calidad si todo el IC 95% cae dentro de ±EQUIV_MARGIN; si no, mejor/peor si el IC no cruza 0 y
    p(Holm) < 0.05; si no, no concluyente."""
    if t["lo"] > -EQUIV_MARGIN and t["hi"] < EQUIV_MARGIN:
        return "equivalentes"
    if t["p_holm"] < 0.05 and t["hi"] < 0:
        return "nuestro_mejor"
    if t["p_holm"] < 0.05 and t["lo"] > 0:
        return "control_mejor"
    return "no_concluyente"


def mechanism(rows, agg, best_refs, n_boot=2000, seed=0):
    """Compara el caminito contra cada control con el MISMO número de subpasos k (todas las k) y, aparte, contra el
    k del control cuyo costo se parece más al del caminito con su k elegido en validación (a igual cómputo).
    Holm por dataset sobre todas las comparaciones. La decisión se toma con el k elegido en VALIDACIÓN."""
    by = {}
    for r in rows:
        by.setdefault((r["dataset"], r["config"]), []).append(r)
    out = {}
    for ds in _ds_sorted({r["dataset"] for r in rows}):
        present = [m for m in MECH_COMPARE if any(d2 == ds and a["method"] == m for (d2, _), a in agg.items())]
        if not present or (ds, REF) not in agg:
            continue
        ref_cfg = best_refs.get(ds, REF)
        kstar = _split_k(ref_cfg)[1]
        a_ref = agg.get((ds, ref_cfg))
        tests = []
        for m in present:
            for k in CAM_KS:
                cr, cm = _cfg_k(REF, k), _cfg_k(m, k)
                if (ds, cr) in by and (ds, cm) in by:
                    t = _pair_diff(by[(ds, cr)], by[(ds, cm)], "ged100", n_boot, seed)
                    if t:
                        tests.append(dict(t, dataset=ds, control=m, k=k, k_ref=k, ref=cr, config=cm,
                                          kind="mismos pasos"))
            opts = []
            for k in CAM_KS:
                a = agg.get((ds, _cfg_k(m, k)))
                if a and a_ref and _num(a.get("gmacs100")) and _num(a_ref.get("gmacs100")) and a_ref["gmacs100"] > 0:
                    opts.append((abs(math.log(a["gmacs100"] / a_ref["gmacs100"])), k))
            if opts:
                kc = min(opts)[1]
                if kc != kstar and (ds, _cfg_k(m, kc)) in by and (ds, ref_cfg) in by:
                    t = _pair_diff(by[(ds, ref_cfg)], by[(ds, _cfg_k(m, kc))], "ged100", n_boot, seed)
                    if t:
                        tests.append(dict(t, dataset=ds, control=m, k=kc, k_ref=kstar, ref=ref_cfg,
                                          config=_cfg_k(m, kc), kind="mismo cómputo"))
        if tests:
            for t, q in zip(tests, _holm(np.array([t["p"] for t in tests]))):
                t["p_holm"] = float(q)
                t["clase"] = _mech_class(t)
        dec = {}
        for m in present:
            t = next((x for x in tests if x["control"] == m and x["k"] == kstar and x["kind"] == "mismos pasos"), None)
            dec[m] = t
        hp = {}  # parámetros de las cabezas, con la configuración REAL de cada corrida (su config.json)
        for m in [REF] + present:
            r0 = next((r for r in rows if r["dataset"] == ds and r["method"] == m), None)
            try:
                with open(os.path.join(r0["path"], "config.json")) as f:
                    c = json.load(f)
                mod = build_model(c, int((c.get("data_meta") or {}).get("C", 1)))
                hp[m] = int(sum(p.numel() for p in mod.heads.parameters()))
            except Exception:  # noqa: BLE001
                pass
        out[ds] = dict(kstar=kstar, ref=ref_cfg, tests=tests, decision=dec, present=present, head_params=hp)
    return out


_MECH_TXT = {
    "cam_d0_shared": {
        "nuestro_mejor": "✅ Leer una profundidad distinta en cada tramo del flujo da MEJOR GED que iterar una sola cabeza "
                         "sobre las features finales (tipo DDP), con los mismos pasos.",
        "equivalentes": "➖ Misma calidad que UNA cabeza iterada sobre las features finales (tipo DDP). El aporte del "
                        "caminito sería de costo: sus cabezas cuestan {r} lo de esa cabeza por muestra.",
        "control_mejor": "❌ UNA cabeza iterada sobre las features finales es MEJOR: el beneficio viene de iterar una "
                         "cabeza ligera sobre features ya calculadas, no de la profundidad.",
        "no_concluyente": "➖ No concluyente frente a una sola cabeza sobre d0 (ni mejor, ni peor, ni equivalente "
                          "dentro de ±{m})."},
    "cam_d0x4": {
        "nuestro_mejor": "✅ Con el mismo número de cabezas especializadas por tramo, ponerlas a distintas profundidades "
                         "es MEJOR que ponerlas todas al final: lo que ayuda es la profundidad, no solo tener varias "
                         "cabezas.",
        "equivalentes": "➖ Igual que 4 cabezas por tramo todas al final: la profundidad no cambia la calidad; solo "
                        "abarata (cabezas a {r} del costo).",
        "control_mejor": "❌ 4 cabezas por tramo todas al final son MEJORES: la profundidad no ayuda en calidad.",
        "no_concluyente": "➖ No concluyente frente a 4 cabezas sobre d0."},
    "cam_dec_rev": {
        "nuestro_mejor": "✅ El orden importa: grueso→fino (el nuestro) es MEJOR que fino→grueso.",
        "equivalentes": "➖ El orden no cambia la calidad: no afirmar que 'grueso al inicio' sea necesario.",
        "control_mejor": "❌ El orden inverso (fino→grueso) es MEJOR: revisar la motivación de 'grueso al inicio'.",
        "no_concluyente": "➖ No concluyente sobre el orden de los sitios."},
    "cam_dec_ch16": {
        "nuestro_mejor": "Las cabezas de 32 canales (las nuestras) son mejores que las de 16.",
        "equivalentes": "Las cabezas de 16 canales dan la misma calidad con {rc} del costo por muestra: se pueden "
                        "reportar como variante ligera.",
        "control_mejor": "Las cabezas de 16 canales son mejores (y más baratas). Si cambias la configuración "
                         "principal, justifícalo con la validación, no con esta prueba.",
        "no_concluyente": "Cabezas de 16 vs 32 canales: no concluyente."},
}


def _cost_ratio(agg, ds, cfg_ctrl, cfg_ref):
    a, b = agg.get((ds, cfg_ctrl)), agg.get((ds, cfg_ref))
    if a and b and _num(a.get("macs_extra")) and _num(b.get("macs_extra")) and a["macs_extra"] > 0:
        return b["macs_extra"] / a["macs_extra"]  # costo por muestra extra del nuestro / del control
    return float("nan")


def _mech_line(ds, m, t, agg):
    ratio = _cost_ratio(agg, ds, t["config"], t["ref"])
    r = f"{ratio:.2f}×" if _num(ratio) else "?"  # costo por muestra del nuestro / del control
    rc = f"{1 / ratio:.2f}×" if _num(ratio) and ratio > 0 else "?"  # del control / del nuestro
    txt = _MECH_TXT[m][t["clase"]].format(r=r, rc=rc, m=EQUIV_MARGIN)
    warn = f" ⚠️ solo {t['n_seeds']} semilla(s): preliminar." if t["n_seeds"] < 3 else ""
    return (f"- **{label(m)}** (k={t['k']}): ΔGED(100) = {t['diff']:+.4f} [{t['lo']:+.4f}, {t['hi']:+.4f}], "
            f"p(Holm) = {t['p_holm']:.2g} → {txt}{warn}")


_REV_CAVEAT = ("  - ⚠️ Este control confunde dos cosas: la última actualización de Euler deja la máscara final igual a la "
               "predicción de la última cabeza (s ← x̂1 en el último paso), y en el orden inverso esa cabeza lee el "
               "cuello, la resolución más baja. Lo que permite afirmar es que la cabeza que da la salida debe leer "
               "features finas, no que el orden grueso→fino sea necesario en sí.")


def mechanism_summary(mech, agg):
    """Lectura de los controles. (v2.5) La regla pre-registrada se aplica en el NÚCLEO: los datasets donde corrieron
    los tres controles (LIDC y REFUGE). Un control que además corrió en otros datasets (la cabeza tipo DDP en los
    recortes HPU e IMA++, v2.5) se reporta aparte, como extensión decidida después de ver el núcleo."""
    lines = [f"Regla fijada antes de ver estos resultados: Δ = nuestro − control en GED(100), con el k elegido en "
             f"validación para el caminito y el MISMO k para el control. *Misma calidad* si todo el IC 95% cae dentro "
             f"de ±{EQUIV_MARGIN}; *mejor/peor* si el IC no cruza 0 y p(Holm) < 0.05; si no, *no concluyente*.\n"]
    verdicts = {}
    for ds, M in mech.items():
        lines.append(f"\n**{DS_NAMES.get(ds, ds)}** (caminito con k={M['kstar']}, elegido en validación):\n")
        for m in M["present"]:
            t = M["decision"].get(m)
            if not t:
                lines.append(f"- {label(m)}: sin corrida con k={M['kstar']} todavía.")
                continue
            lines.append(_mech_line(ds, m, t, agg))
            verdicts.setdefault(m, {})[ds] = t["clase"]
    # v2.4.1: las cabezas de 16 canales son una variante, no un control: un dataset donde solo se probó esa variante
    # (p. ej. lidc_hpu en la v2.3) no entra en la lectura.
    ctrl = {m: v for m, v in verdicts.items() if m in MECH_METHODS}
    if not ctrl:
        return lines
    full = [m for m in MECH_METHODS if m in ctrl]
    core = sorted(set.intersection(*(set(ctrl[m]) for m in full)), key=lambda d: DS_ORDER.index(d)
                  if d in DS_ORDER else 99) if len(full) == len(MECH_METHODS) else []
    if not core:  # no corrieron los tres controles en ningún dataset: la regla en todos los que tengan alguno
        core = _ds_sorted({d for v in ctrl.values() for d in v})
    core_txt = ", ".join(DS_NAMES.get(d, d) for d in core)
    cov = {m: {d: c for d, c in v.items() if d in core} for m, v in ctrl.items()}
    lines.append(f"\n**Qué se puede afirmar en el paper** (regla fijada antes; se aplica donde corrieron los controles: "
                 f"{core_txt}; solo lo que se cumple en todos ellos):\n")

    def all_(m, cls):
        v = cov.get(m, {})
        return bool(v) and len(v) == len(core) and all(c in cls for c in v.values())

    if all_("cam_d0_shared", ("nuestro_mejor",)) and all_("cam_d0x4", ("nuestro_mejor",)):
        lines.append("- ✅ **Mecanismo:** asignar los tramos del flujo a distintas profundidades mejora la calidad frente "
                     "a una cabeza única (tipo DDP) y frente a cabezas por tramo en el mismo sitio. Se puede afirmar "
                     "'tiempo = profundidad' como causa de la mejora.")
    elif all_("cam_d0_shared", ("nuestro_mejor", "equivalentes")) and all_("cam_d0x4", ("nuestro_mejor", "equivalentes")):
        lines.append("- ➖ **Costo, no calidad:** el caminito no pierde calidad frente a poner las cabezas al final, y "
                     "sus cabezas son más baratas porque los primeros tramos trabajan a baja resolución. Encuadre: "
                     "'asignar los primeros pasos del flujo a features gruesas ahorra cómputo sin perder calidad'. "
                     "No afirmar que la profundidad mejore la calidad.")
    elif any(c == "control_mejor" for m in ("cam_d0_shared", "cam_d0x4") for c in cov.get(m, {}).values()):
        lines.append("- ❌ **Reencuadrar:** al menos en un dataset, poner las cabezas al final es mejor. El aporte "
                     "defendible es 'tronco una vez + cabezas ligeras iteradas', con su análisis de costo; no afirmar "
                     "'tiempo = profundidad' como mecanismo.")
    else:
        lines.append("- ➖ **No concluyente o mixto entre datasets:** reportar los controles tal cual y no afirmar el "
                     "mecanismo; el claim que queda es el de calidad–costo frente a los rivales.")
    mixed = [m for m in ("cam_d0_shared", "cam_d0x4") if len(set(cov.get(m, {}).values())) > 1]
    if mixed:  # descriptivo: no cambia la regla, solo dice dónde gana cada uno
        det = "; ".join(f"{label(m)}: " + ", ".join(f"{DS_NAMES.get(d, d)} → {_CLS_TXT.get(c, c)}"
                                                    for d, c in sorted(cov[m].items())) for m in mixed)
        lines.append(f"  - Mixto entre datasets. {det}.")
    rv = cov.get("cam_dec_rev", {})
    if rv:
        con = ", ".join(DS_NAMES.get(d, d) for d in core if d in rv)
        falta = ", ".join(DS_NAMES.get(d, d) for d in core if d not in rv)
        if all(c == "nuestro_mejor" for c in rv.values()) and not falta:
            lines.append(f"- ✅ **Orden:** grueso→fino es mejor que fino→grueso en todos los datasets con controles ({con}).")
        elif all(c == "nuestro_mejor" for c in rv.values()):
            lines.append(f"- ➖ **Orden:** grueso→fino es mejor en {con}, pero no se probó en {falta}: acotar el claim a "
                         f"{con}.")
        else:
            lines.append("- ➖ **Orden:** no se sostiene en todos los datasets que grueso→fino sea mejor; no afirmarlo.")
        lines.append(_REV_CAVEAT)
    ext = {m: {d: c for d, c in v.items() if d not in core} for m, v in ctrl.items()}
    ext = {m: v for m, v in ext.items() if v}
    if ext:
        lines.append("\n**Extensión (v2.5; decidida después de ver los datasets de arriba, así que se reporta aparte y "
                     "no cambia la lectura):**\n")
        for m, v in ext.items():
            name = label(m).replace("Control: ", "").replace("UNA ", "una ")
            where = ", ".join(DS_NAMES.get(d, d) for d in _ds_sorted(v))
            det = ", ".join(f"{DS_NAMES.get(d, d)} → {_CLS_TXT.get(c, c)}" for d, c in sorted(v.items()))
            cl = set(v.values())
            if cl == {"nuestro_mejor"}:
                txt = f"✅ el caminito también es mejor que {name} en {where}."
            elif "control_mejor" in cl:
                txt = (f"❌ en algún dataset gana {name} ({det}): acotar cualquier claim frente a ese control a "
                       f"{core_txt}.")
            elif cl <= {"nuestro_mejor", "equivalentes"}:
                txt = f"➖ el caminito no pierde frente a {name} ({det})."
                if cov.get(m) and set(cov[m].values()) == {"nuestro_mejor"}:
                    txt += f" La ventaja en calidad de {core_txt} no se repite en todos."
            else:
                txt = f"➖ no concluyente en parte ({det})."
            lines.append(f"- **{label(m)}** en {where}: {txt}")
    return lines


_CLS_TXT = {"nuestro_mejor": "gana el caminito", "control_mejor": "gana el control", "equivalentes": "misma calidad",
            "no_concluyente": "no concluyente"}


def mechanism_md(mech, agg, outdir):
    """mecanismo.md: tabla con todas las k de cada control, pruebas pareadas (mismos pasos y mismo cómputo) y lectura."""
    md = ["# Controles del mecanismo\n",
          "Cada fila es una configuración evaluada con el mismo entrenamiento y k subpasos por cabeza (4·k pasos de "
          "Euler en total). Δ = nuestro (caminito, mismo k) − control en GED(100), por imagen y promediando semillas "
          "comunes; IC 95% por bootstrap; p de Wilcoxon con Holm por dataset.\n",
          "- **Una cabeza compartida sobre d0 (tipo DDP):** la misma cabeza del caminito, pero una sola, leyendo las "
          "features finales del decoder en todos los tramos (condicionada en t).",
          "- **4 cabezas por tramo, todas sobre d0:** separa 'tener varias cabezas especializadas' de 'leer "
          "profundidades distintas'.",
          "- **Orden inverso:** los mismos 4 sitios del caminito, pero el primer tramo (puro ruido) lee las features "
          "más finas y el último las del cuello.",
          "- **Cabezas de 16 canales:** variante más barata del caminito (3 semillas en la v2.4).",
          "- **(v2.5) La cabeza tipo DDP en los recortes HPU e IMA++** es una extensión decidida después de ver LIDC y "
          "REFUGE: la lectura la reporta aparte.\n"]
    for ds, M in mech.items():
        md.append(f"\n## {DS_NAMES.get(ds, ds)}\n")
        md.append(f"k elegido en validación para el caminito: **{M['kstar']}**.\n")
        md.append("| Configuración | k | GED 16 ↓ | GED 100 ↓ | HM-IoU rect. ↑ | HM-IoU repl. ↑ | Dice ↑ | ECE ↓ | "
                  "GMACs (100) | GMACs por muestra extra | ms (100) | Parámetros | Semillas | "
                  "Δ GED100 vs nuestro (mismo k) | p (Holm) |")
        md.append("|---" * 15 + "|")
        tmap_ = {(t["config"], t["kind"]): t for t in M["tests"]}
        for m in [REF] + M["present"]:
            for k in CAM_KS:
                a = agg.get((ds, _cfg_k(m, k)))
                if not a:
                    continue
                t = tmap_.get((_cfg_k(m, k), "mismos pasos"))
                d = f"{t['diff']:+.4f} [{t['lo']:+.4f}, {t['hi']:+.4f}]" if t else "–"
                p = f"{t['p_holm']:.2g}" if t else "–"
                star = " ← k elegido" if m == REF and k == M["kstar"] else ""
                par = f"{a['params'] / 1e6:.2f}M" if _num(a.get("params")) else "–"
                n_hp = (M.get("head_params") or {}).get(m)
                if n_hp:
                    par += f" ({n_hp / 1e3:.0f}k en cabezas)" if n_hp >= 1000 else f" ({n_hp} en cabezas)"
                extra = _fmt_cost(a["macs_extra"] / 1e9) if _num(a.get("macs_extra")) else "–"
                md.append(f"| {label(m)}{star} | {k} | {_fmt(a, 'ged16')} | {_fmt(a, 'ged100')} | "
                          f"{_fmt(a, 'hm_rect100')} | {_fmt(a, 'hm_rep16')} | {_fmt(a, 'dice_fssn')} | {_fmt(a, 'ece')} | "
                          f"{_fmt_cost(a['gmacs100'])} | {extra} | {_fmt_cost(a.get('ms100'))} | {par} | {a['n']} | "
                          f"{d} | {p} |")
        eq = [t for t in M["tests"] if t["kind"] == "mismo cómputo"]
        if eq:
            md.append("\n**A igual cómputo** (el k del control cuyo costo con 100 muestras se parece más al del caminito "
                      f"con k={M['kstar']}):\n")
            for t in eq:
                ra, rb = agg.get((ds, t["ref"])), agg.get((ds, t["config"]))
                cost = (f" ({_fmt_cost(ra['gmacs100'])} vs {_fmt_cost(rb['gmacs100'])} GMACs)"
                        if ra and rb and _num(ra.get("gmacs100")) and _num(rb.get("gmacs100")) else "")
                md.append(f"- vs {label(t['control'])} con k={t['k']}{cost}: ΔGED(100) = {t['diff']:+.4f} "
                          f"[{t['lo']:+.4f}, {t['hi']:+.4f}], p(Holm) = {t['p_holm']:.2g}.")
    md.append("\n# Lectura\n")
    md += mechanism_summary(mech, agg)
    with open(os.path.join(outdir, "mecanismo.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    with open(os.path.join(outdir, "tabla_mecanismo.tex"), "w") as f:
        f.write(_latex_mech(mech, agg))
    return "\n".join(md)


def budget_check(rows, n_boot=2000, seed=0):
    """Control de convergencia: cada método con el doble de iteraciones contra sí mismo con el presupuesto normal (mismas
    semillas) y, con 2×, el caminito contra Flow-SSN y FM. ¿Cambia el orden si todos entrenan más?"""
    by = {}
    for r in rows:
        by.setdefault((r["dataset"], r["config"]), []).append(r)
    out = {}
    for ds in _ds_sorted({r["dataset"] for r in rows}):
        if not any(r["dataset"] == ds and r["method"] in BUDGET_METHODS for r in rows):
            continue
        ch1, ch2 = best_k_refs(rows, REF).get(ds, REF), best_k_refs(rows, "cam_dec_2x").get(ds, "cam_dec_2x")
        items = []
        for m1, m2 in BUDGET_PAIRS:
            c1, c2 = (ch1, ch2) if m1 == REF else (m1, m2)
            r2 = by.get((ds, c2), [])
            if not r2:
                continue
            seeds = sorted(r["seed"] for r in r2)
            r1 = [r for r in by.get((ds, c1), []) if r["seed"] in seeds]
            t = _pair_diff(r2, r1, "ged100", n_boot, seed) if r1 else None  # Δ = 2× − 1× (negativo: mejoró)
            items.append(dict(m1=m1, m2=m2, c1=c1, c2=c2, seeds=seeds, T=r2[0].get("T"),
                              g1=float(np.mean([r["ged100"] for r in r1])) if r1 else float("nan"),
                              g2=float(np.mean([r["ged100"] for r in r2])),
                              best2=[(r.get("best_it"), r.get("iters")) for r in r2], t=t))
        vs = []
        cam2 = by.get((ds, ch2))
        for m2 in ("flowssn_2x", "fm_2x"):
            if cam2 and by.get((ds, m2)):
                t = _pair_diff(cam2, by[(ds, m2)], "ged100", n_boot, seed)  # Δ = nuestro − otro, ambos con 2×
                if t:
                    vs.append(dict(other=m2, t=t, T=by[(ds, m2)][0].get("T")))
        out[ds] = dict(items=items, vs=vs, ch1=ch1, ch2=ch2)
    return out


def budget_md(budget, outdir):
    md = ["# Control de convergencia: el doble de iteraciones\n",
          "Mismo protocolo, con el doble de iteraciones (y el mismo número de validaciones), para el caminito, "
          "Flow-SSN y FM. El caminito usa en cada presupuesto el k elegido en validación. Δ = 2× − 1× en GED(100) por "
          "imagen, con las mismas semillas (negativo: mejoró con más entrenamiento).\n"]
    lines = []
    for ds, B in budget.items():
        md.append(f"\n## {DS_NAMES.get(ds, ds)}\n")
        md.append("| Método | GED 100 (1×) | GED 100 (2×) | Δ (2× − 1×) [IC 95%] | Mejor punto con 2× (it / total) | Semillas |")
        md.append("|---|---|---|---|---|---|")
        for it in B["items"]:
            t = it["t"]
            d = f"{t['diff']:+.4f} [{t['lo']:+.4f}, {t['hi']:+.4f}]" if t else "–"
            bp = ", ".join(f"{b}/{n}" for b, n in it["best2"] if b is not None)
            md.append(f"| {label(it['c1'], it.get('T'))} | {it['g1']:.4f} | {it['g2']:.4f} | {d} | {bp or '–'} | "
                      f"{it['seeds']} |")
        if B["vs"]:
            md.append("\n**Con 2× para todos, el caminito contra:**\n")
            for v in B["vs"]:
                t = v["t"]
                md.append(f"- {label(v['other'], v.get('T'))}: ΔGED(100) = {t['diff']:+.4f} [{t['lo']:+.4f}, {t['hi']:+.4f}] "
                          f"(nuestro − otro; {t['n_seeds']} semilla(s), {t['n_images']} imágenes).")
        g = {it["m1"]: (it["g1"], it["g2"]) for it in B["items"]}
        if REF in g and "flowssn" in g:
            same = (g[REF][0] <= g["flowssn"][0]) == (g[REF][1] <= g["flowssn"][1])
            lines.append(f"- {DS_NAMES.get(ds, ds)}: con el doble de iteraciones el orden caminito vs Flow-SSN "
                         + ("**se mantiene**." if same else "**cambia**: revisa la discusión de presupuesto.")
                         + f" (1×: {g[REF][0]:.4f} vs {g['flowssn'][0]:.4f}; 2×: {g[REF][1]:.4f} vs {g['flowssn'][1]:.4f})")
        late = [it for it in B["items"] if any(b is not None and n and b >= n for b, n in it["best2"])]
        if late:
            lines.append(f"- {DS_NAMES.get(ds, ds)}: todavía mejorando al final con 2× (mejor punto en la última "
                         f"validación): {', '.join(label(it['c2'], it.get('T')) for it in late)}.")
    md.append("\n# Lectura\n")
    md += lines or ["- Sin datos suficientes todavía."]
    with open(os.path.join(outdir, "presupuesto.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    return lines


def _latex_mech(mech, agg):
    """Tabla LaTeX de los controles del mecanismo con el k elegido en validación (y el control a igual cómputo)."""
    cols = [("ged16", "GED$_{16}\\downarrow$"), ("ged100", "GED$_{100}\\downarrow$"), ("hm_rect100", "HM-IoU$\\uparrow$"),
            ("dice_fssn", "Dice$\\uparrow$")]
    out = ["% Generado por flowseg " + __version__ + " (requiere \\usepackage{booktabs})",
           "\\begin{table}[t]\\centering\\small", "\\setlength{\\tabcolsep}{3pt}",
           "\\begin{tabular}{lc" + "c" * len(cols) + "cc}", "\\toprule",
           "Variant & $k$ & " + " & ".join(h for _, h in cols) + " & GMACs$_{100}$ & Head params \\\\"]
    n_blocks = 0
    for ds, M in mech.items():
        tmap_ = {(t["config"], t["ref"]): t for t in M["tests"]}
        rows = [(M["ref"], None)]
        for m in M["present"]:
            if m == "cam_dec_ch16":
                continue
            rows.append((_cfg_k(m, M["kstar"]), M["ref"]))
            for t in M["tests"]:
                if t["control"] == m and t["kind"] == "mismo cómputo":
                    rows.append((t["config"], t["ref"]))
        if len(rows) == 1:  # v2.4.1: dataset sin controles (p. ej. solo cabezas de 16): no va en esta tabla
            continue
        n_blocks += 1
        out += ["\\midrule", f"\\multicolumn{{{len(cols) + 4}}}{{l}}{{\\textit{{{DS_NAMES.get(ds, ds)}}}}} \\\\"]
        for cfgn, ref in rows:
            a = agg.get((ds, cfgn))
            if not a:
                continue
            t = tmap_.get((cfgn, ref)) if ref else None
            sig = t is not None and t.get("p_holm", 1) < 0.05 and (t["hi"] < 0 or t["lo"] > 0)
            cells = []
            for k, _ in cols:
                m_, s_ = a.get(k), a.get(k + "_sd")
                v = "--" if not _num(m_) else f"{m_:.3f}" + (f"\\scriptsize{{$\\pm${s_:.3f}}}" if a["n"] > 1 and _num(s_) else "")
                cells.append(v + ("$^\\dagger$" if sig and k == "ged100" else ""))
            base, kk = _split_k(cfgn)
            name = paper_name(base)
            if base == REF:
                name = "\\textbf{" + name + "}"
            n_hp = (M.get("head_params") or {}).get(base)
            hp = f"{n_hp / 1e3:.0f}k" if n_hp and n_hp >= 1000 else (str(n_hp) if n_hp else "--")
            out.append(f"{name} & {kk} & " + " & ".join(cells) + f" & {_fmt_cost(a['gmacs100'])} & {hp} \\\\")
    if not n_blocks:
        return "% Generado por flowseg " + __version__ + ": todavía no hay controles del mecanismo que tabular.\n"
    out += ["\\bottomrule", "\\end{tabular}",
            "\\caption{Mechanism controls (same trunk, head and training). $k$: sub-steps per head ($4k$ Euler steps); "
            "ours uses the $k$ chosen on validation. Controls are shown with the same $k$ and, below each, with the $k$ "
            "of matching compute. $^\\dagger$: significant GED$_{100}$ difference w.r.t.\\ ours under the pre-specified "
            "rule: the 95\\% bootstrap CI of the paired per-image difference excludes 0 and the paired Wilcoxon test "
            "over test images gives $p<0.05$ after Holm correction.}", "\\end{table}"]
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------- figuras
SURF, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
COLOR_OF = {"cam": CAT[3], "fm": CAT[4], "flowssn": CAT[6], "ssn": CAT[2], "prob_unet": CAT[1], "unet": CAT[0]}


def _color(cfg_name):
    if cfg_name.startswith("cam"):
        return COLOR_OF["cam"]
    for k in ("flowssn", "prob_unet", "ssn", "unet", "fm"):
        if cfg_name.startswith(k):
            return COLOR_OF[k]
    return CAT[7]


def _style():
    import matplotlib
    import matplotlib.pyplot as plt
    if "inline" not in matplotlib.get_backend().lower():
        try:
            matplotlib.use("Agg")
        except Exception:  # noqa: BLE001
            pass
    plt.rcParams.update({
        "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF, "axes.edgecolor": AXIS,
        "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.titlecolor": INK, "font.size": 9.5,
        "legend.frameon": False, "axes.axisbelow": True})
    return plt


def _frame(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_color(AXIS)
        s.set_linewidth(0.6)


_FIG_LANG = ["es"]  # idioma de las figuras: "es" (para leer aquí, en figs/) o "en" (para el paper, en figs_en/)
DS_NAMES_EN = {"lidc": "LIDC-IDRI", "lidc_hpu": "LIDC-IDRI (HPU crops)", "refuge": "REFUGE-MultiRater",
               "ima": "IMA++ (ISIC)", "synth": "Synthetic"}
FIG_FILES_EN = {"1_calidad_vs_costo": "1_quality_vs_cost", "2_metricas": "2_metrics", "3_anytime": "3_anytime",
                "4_ejemplos": "4_examples", "5_entrenamiento": "5_training", "6_ablaciones": "6_ablations",
                "7_mecanismo": "7_mechanism", "8_cualitativa": "8_qualitative"}


def _en():
    return _FIG_LANG[0] == "en"


def _T(es, en):
    """Texto de una figura en el idioma activo."""
    return en if _en() else es


def _dsn(ds):
    return (DS_NAMES_EN if _en() else DS_NAMES).get(ds, ds)


def _flab(cfg_name, T=None):
    """Nombre de un método en una figura; en inglés es el mismo de las tablas LaTeX (paper_name)."""
    if not _en():
        return label(cfg_name, T)
    if T and "_2x" not in cfg_name and cfg_name.startswith(("fm", "flowssn")):
        return f"Flow matching (T={int(T)})" if cfg_name.startswith("fm") else f"Flow-SSN (T={int(T)})"
    return paper_name(cfg_name)


def _save(fig, figdir, ds, key):
    """<ds>_<key>.png; en inglés con nombre en inglés, a 200 dpi y también en PDF (vectorial, para la revista)."""
    if _en():
        base = os.path.join(figdir, f"{ds}_{FIG_FILES_EN.get(key, key)}")
        fig.savefig(base + ".png", dpi=200, bbox_inches="tight")
        fig.savefig(base + ".pdf", bbox_inches="tight")
    else:
        fig.savefig(os.path.join(figdir, f"{ds}_{key}.png"), dpi=160, bbox_inches="tight")


def _declutter(ax, texts, points=(), lines=(), pad=1.5, r_point=6.0, r_line=2.2, reach=48.0, step=3.0):
    """Coloca etiquetas hechas con ax.annotate(..., textcoords="offset points") para que no se enciman entre sí ni
    tapen puntos (coordenadas de datos) o líneas (pares xs, ys en datos; también las barras de error). Una por una,
    en el orden dado, cada etiqueta va al lugar libre más cercano a donde se puso (búsqueda en una rejilla de
    `step` puntos hasta `reach` puntos); si no hay ninguno libre, al que menos tapa. Si queda lejos de su punto, se
    dibuja una línea guía tenue. pad, r_point, r_line, reach y step van en puntos tipográficos. Llamar con la
    geometría ya final (después de tight_layout). Devuelve cuántos pares de etiquetas siguen encimados (0 = limpio)
    y deja el detalle en ax._declutter_report."""
    texts = [t for t in texts if t is not None and t.get_text()]
    if not texts:
        ax._declutter_report = dict(labels=0, overlaps=0, covering=0)
        return 0
    fig = ax.figure
    ax.set_xlim(ax.get_xlim())  # fija los límites: las guías no deben reescalar los ejes
    ax.set_ylim(ax.get_ylim())
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    pt = fig.dpi / 72.0  # puntos -> pixeles
    pad, r_point, r_line, reach, step = pad * pt, r_point * pt, r_line * pt, reach * pt, step * pt
    H = np.array([[bb.x0 - pad, bb.y0 - pad, bb.x1 + pad, bb.y1 + pad]
                  for bb in (t.get_window_extent(rend) for t in texts)], float)
    obs = [(p[0], p[1], r_point) for p in (ax.transData.transform(np.asarray(points, float)) if len(points) else [])]
    for xs, ys in lines:  # puntos cada ≈3 px a lo largo de cada línea (en pantalla)
        Q = ax.transData.transform(np.column_stack([np.asarray(xs, float), np.asarray(ys, float)]))
        for (x0, y0), (x1, y1) in zip(Q[:-1], Q[1:]):
            n = max(2, int(np.hypot(x1 - x0, y1 - y0) / 3) + 1)
            obs += [(x0 + (x1 - x0) * u, y0 + (y1 - y0) * u, r_line) for u in np.linspace(0, 1, n)]
    O = np.array(obs, float) if obs else np.zeros((0, 3))
    A = ax.get_window_extent(rend)
    g = np.arange(-reach, reach + step / 2, step)
    DX, DY = np.meshgrid(g, g)
    C = np.column_stack([DX.ravel(), DY.ravel()])
    C = C[np.argsort(np.hypot(C[:, 0], C[:, 1]), kind="stable")]  # del desplazamiento más chico al más grande

    def overlap(boxes, others, r=None):
        """Área encimada de cada caja (n,4) con cada obstáculo: cajas (m,4) u obstáculos (m,3) = centro y radio."""
        if not len(others):
            return np.zeros(len(boxes))
        if r is None:
            x0, y0, x1, y1 = (others[:, i][None, :] for i in range(4))
        else:
            x0, y0 = (others[:, 0] - others[:, 2])[None, :], (others[:, 1] - others[:, 2])[None, :]
            x1, y1 = (others[:, 0] + others[:, 2])[None, :], (others[:, 1] + others[:, 2])[None, :]
        ox = np.minimum(boxes[:, 2:3], x1) - np.maximum(boxes[:, 0:1], x0)
        oy = np.minimum(boxes[:, 3:4], y1) - np.maximum(boxes[:, 1:2], y0)
        return (np.clip(ox, 0, None) * np.clip(oy, 0, None)).sum(1)

    placed = np.zeros((0, 4))
    B = H.copy()
    for i in range(len(H)):
        cand = H[i][None, :] + np.column_stack([C[:, 0], C[:, 1], C[:, 0], C[:, 1]])
        inside = (cand[:, 0] >= A.x0) & (cand[:, 2] <= A.x1) & (cand[:, 1] >= A.y0) & (cand[:, 3] <= A.y1)
        if not inside.any():
            inside[:] = True
        cost = overlap(cand, O, r=True) + 4.0 * overlap(cand, placed)
        cost[~inside] = np.inf
        free = np.where(cost <= 0)[0]
        j = int(free[0]) if len(free) else int(np.argmin(cost))
        B[i] = cand[j]
        placed = np.vstack([placed, B[i][None, :]])
    k = 72.0 / fig.dpi  # pixeles -> puntos
    inv = ax.transData.inverted()
    for t, b, h in zip(texts, B, H):
        dx, dy = b[0] - h[0], b[1] - h[1]
        if not (dx or dy):
            continue
        ox, oy = t.xyann
        t.xyann = (ox + dx * k, oy + dy * k)
        px, py = ax.transData.transform(t.xy)
        qx, qy = min(max(px, b[0] + pad), b[2] - pad), min(max(py, b[1] + pad), b[3] - pad)
        if np.hypot(qx - px, qy - py) > 12 * pt:  # lejos de su punto: guía hasta el borde más cercano de la etiqueta
            (x0, y0), (x1, y1) = inv.transform([(px, py), (qx, qy)])
            ax.plot([x0, x1], [y0, y1], color=MUTED, lw=0.6, alpha=0.8, zorder=1)
    left = 0
    for i in range(len(B)):
        for j in range(i + 1, len(B)):
            if (min(B[i, 2], B[j, 2]) - max(B[i, 0], B[j, 0]) > pad
                    and min(B[i, 3], B[j, 3]) - max(B[i, 1], B[j, 1]) > pad):
                left += 1
    hits = 0  # etiquetas (sin el margen) que todavía tapan el centro de un punto o una línea
    if len(O):
        core = np.column_stack([O[:, 0], O[:, 1], O[:, 2] * 0.5])
        inner = np.column_stack([B[:, 0] + pad, B[:, 1] + pad, B[:, 2] - pad, B[:, 3] - pad])
        hits = int((overlap(inner, core, r=True) > 0).sum())
    ax._declutter_report = dict(labels=len(B), overlaps=left, covering=hits)
    return left


SHORT = {"unet": "U-Net", "prob_unet": "Prob. U-Net", "ssn": "SSN", "cam_dec": "Caminito",
         "cam_dec_local": "Caminito local"}
SHORT_EN = {"unet": "U-Net", "prob_unet": "Prob. U-Net", "ssn": "SSN", "cam_dec": "Ours",
            "cam_dec_local": "Ours (local)"}
EX_NAMES_EN = {"cam_dec": "Ours", "fm": "Flow matching (T=8)", "flowssn": "Flow-SSN (T=50)", "ssn": "SSN",
               "prob_unet": "Prob. U-Net", "unet": "U-Net"}


def _short(a):
    c, T, k = a["config"], a.get("T"), a.get("k")
    if c.startswith("fm"):
        return f"FM T={T}"
    if c.startswith("flowssn"):
        return f"Flow-SSN T={T}"
    base = (SHORT_EN if _en() else SHORT).get(a["method"], a["method"])
    return base + (f" k={k}" if k and int(k) > 1 else "")


def fig_pareto(plt, agg, ds, figdir, show, ours=None):
    A = [a for (d2, _), a in agg.items() if d2 == ds and a["method"] in CORE]
    if not A:
        return
    fig, axs = plt.subplots(1, 2, figsize=(14, 5.4))
    todo = []
    for ax, S in zip(axs, (100, 16)):
        gx, gy, gs = f"gmacs{S}", f"ged{S}", f"ged{S}_sd"
        pts = [a for a in A if _num(a.get(gy)) and _num(a.get(gx))]
        if not pts:
            ax.set_visible(False)
            continue

        def sd(a):
            return a[gs] if a["n"] > 1 and _num(a.get(gs)) else 0.0

        # rango en y sin la U-Net determinista (su GED ≈ 0.6 aplasta todo lo demás); si se sale, va marcada al borde
        core = [a for a in pts if a["method"] != "unet"] or pts
        lo, hi = min(a[gy] - sd(a) for a in core), max(a[gy] + sd(a) for a in core)
        pad = 0.1 * (hi - lo) if hi > lo else 0.01
        y0, y1 = lo - pad, hi + 2.2 * pad
        texts, xy, lines = [], [], []
        for fam in ("fm", "flowssn", "cam_dec", "cam_dec_local"):  # barridos de inferencia unidos con línea
            line = sorted([a for a in pts if a["method"] == fam], key=lambda a: a[gx])
            if len(line) > 1:
                xs, ys = [a[gx] for a in line], [a[gy] for a in line]
                ax.plot(xs, ys, color=_color(fam), lw=1.2, alpha=0.6, zorder=2,
                        ls="--" if fam == "cam_dec_local" else "-")
                lines.append((xs, ys))
        first = {}
        for a in sorted(pts, key=lambda a: a[gx]):
            first.setdefault(a["method"], a["config"])
        for a in pts:
            x, y = a[gx], a[gy]
            if y > y1:
                yb = y1 - 0.4 * pad
                ax.plot([x], [yb], marker="^", ms=7, color=_color(a["config"]), mec=SURF, zorder=3)
                xy.append((x, yb))
                texts.append(ax.annotate(f"{_short(a)}: {y:.2f} ↑", (x, yb), textcoords="offset points",
                                         xytext=(6, -3), fontsize=7.5, color=INK2))
                continue
            big = a["config"] in (REF, ours)
            ax.errorbar(x, y, yerr=sd(a) or None, fmt="*" if a["config"] == ours and ours != REF else "o",
                        ms=11 if big else 6, color=_color(a["config"]), mec=SURF, mew=1.2, capsize=2, zorder=3)
            xy.append((x, y))
            if sd(a):
                lines.append(([x, x], [y - sd(a), y + sd(a)]))  # la barra de error también estorba
            fam = a["method"]
            if fam == "cam_dec_local" and a["config"] != first[fam]:
                continue  # la variante local: basta con nombrar su primer punto (su línea va punteada)
            if fam in ("fm", "flowssn", "cam_dec") and a["config"] != first[fam]:
                txt = f"T={a['T']}" if fam != "cam_dec" else f"k={a['k']}"  # el resto del barrido: solo el paso
            else:
                txt = _short(a)
            texts.append(ax.annotate(txt, (x, y), textcoords="offset points", xytext=(5, 4), fontsize=7.5,
                                     color=INK2))
        ax.set_xscale("log")
        ax.set_ylim(y0, y1)
        ax.set_xlabel(_T(f"GMACs por imagen para {S} muestras (log)", f"GMACs per image for {S} samples (log scale)"))
        ax.set_ylabel(_T(f"GED con {S} muestras (↓)", f"GED with {S} samples (lower is better)"))
        ax.set_title(_T(f"{_dsn(ds)}: calidad vs. costo ({S} muestras)", f"{_dsn(ds)}: quality vs. cost ({S} samples)"),
                     loc="left")
        todo.append((ax, texts, xy, lines))
    fig.tight_layout()
    for ax, texts, xy, lines in todo:
        _declutter(ax, texts, xy, lines)
    _save(fig, figdir, ds, "1_calidad_vs_costo")
    plt.show() if show else None
    plt.close(fig)


def fig_metrics(plt, agg, ds, figdir, show, ours=None):
    A = [agg[(ds, c)] for c in MAIN_ORDER if (ds, c) in agg and agg[(ds, c)]["tag"] == ""]
    if ours and ours != REF and (ds, ours) in agg:  # el caminito con k elegido en validación
        i = next((j for j, a in enumerate(A) if a["config"] == REF), len(A) - 1)
        A.insert(i + 1, agg[(ds, ours)])
    if len(A) < 2:
        return
    mets = [("ged100", "GED 100 (↓)"), ("hm_rect100", "HM-IoU rect. (↑)"), ("dice_fssn", "Dice (↑)"),
            ("ncc", _T("NCC incertidumbre (↑)", "Uncertainty NCC (↑)")), ("ece", "ECE (↓)")]
    fig, axs = plt.subplots(1, len(mets), figsize=(3.6 * len(mets), 0.45 * len(A) + 1.6), sharey=True)
    y = np.arange(len(A))[::-1]
    for ax, (k, t) in zip(axs, mets):
        vals = [a.get(k, float("nan")) for a in A]
        err = [a.get(k + "_sd") if a["n"] > 1 else 0 for a in A]
        ax.barh(y, [v if _num(v) else 0 for v in vals], xerr=[e if _num(e) else 0 for e in err], height=0.62,
                color=[_color(a["config"]) for a in A], edgecolor=SURF, lw=1.5, capsize=2,
                error_kw=dict(ecolor=INK2, lw=0.8))
        for yi, v in zip(y, vals):
            if _num(v):
                ax.text(v, yi, f" {v:.3f}", va="center", fontsize=7.5, color=INK2)
        ax.set_title(t, loc="left")
        ax.grid(axis="y", visible=False)
    axs[0].set_yticks(y)
    axs[0].set_yticklabels([_flab(a["config"], a.get("T")) for a in A])
    fig.suptitle(_T(f"{_dsn(ds)}: métricas principales (media ± desviación entre semillas)",
                    f"{_dsn(ds)}: main metrics (mean ± s.d. across seeds)"), x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    _save(fig, figdir, ds, "2_metricas")
    plt.show() if show else None
    plt.close(fig)


def fig_anytime(plt, agg, ds, figdir, show):
    A = [agg[(ds, c)] for c in ("cam_dec", "cam_dec_k2", "fm", "flowssn", "cam_dec_local") if (ds, c) in agg
         and agg[(ds, c)].get("anytime")]
    if not A:
        return
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for a in A:
        v = a["anytime"]
        x = (np.arange(len(v)) + 1) / len(v)
        nm = _flab(a["config"], a.get("T"))
        ax.plot(x, v, marker="o" if len(v) <= 16 else None, ms=4, lw=1.6, color=_color(a["config"]),
                ls="--" if a["config"].endswith(("k2", "local")) else "-",
                label=_T(f"{nm} ({len(v)} pasos)", f"{nm} ({len(v)} steps)"))
    ax.set_xlabel(_T("fracción del recorrido (t)", "fraction of the trajectory (t)"))
    ax.set_ylabel(_T("Dice de la máscara estimada x̂1 vs. consenso", "Dice of the estimated mask x̂1 vs. consensus"))
    ax.set_title(_T(f"{_dsn(ds)}: predicción 'anytime' (1a muestra)", f"{_dsn(ds)}: anytime prediction (first sample)"),
                 loc="left")
    ax.legend(fontsize=8)
    fig.tight_layout()
    _save(fig, figdir, ds, "3_anytime")
    plt.show() if show else None
    plt.close(fig)


def fig_examples(plt, rows, ds, figdir, show, seed=0):
    from matplotlib.colors import LinearSegmentedColormap
    blues = LinearSegmentedColormap.from_list("b", [SURF, "#cde2fb", "#6da7ec", "#2a78d6", "#104281"])
    exs = []
    for c in ("cam_dec", "fm", "flowssn", "ssn", "prob_unet", "unet"):
        r = [x for x in rows if x["dataset"] == ds and x["config"] == c and x["seed"] == seed]
        p = os.path.join(r[0]["path"], "examples.npz") if r else None
        if p and os.path.exists(p):
            exs.append((c, dict(np.load(p))))
    if not exs:
        return
    e0 = exs[0][1]
    nr = e0["nr"]
    ann = e0["ann"].astype(float)
    amean = np.stack([ann[i, :nr[i]].mean(0) for i in range(len(nr))])
    dis = ((amean > 0) & (amean < 1)).reshape(len(nr), -1).sum(1)
    sel = list(np.argsort(-dis)[:4])
    cols = [(_T("Imagen", "Image"), None, None), (_T("Anotadores\n(promedio)", "Annotators\n(mean)"), None, None)]
    for c, e in exs:
        kk = min(2, e["samples"].shape[1])
        nm = (EX_NAMES_EN.get(c, paper_name(c)) if _en()
              else label(c).replace(" (nuestro): decoder", "").replace(" (U-Net iterada, T=8)", ""))
        cols += [(nm + (_T(f"\nmuestra {j + 1}", f"\nsample {j + 1}") if kk > 1 else ""), c, j) for j in range(kk)]
    exd = dict(exs)
    fig, axs = plt.subplots(len(sel), len(cols), figsize=(1.45 * len(cols), 1.6 * len(sel)))
    axs = np.atleast_2d(axs)
    for ri, i in enumerate(sel):
        for ci, (title, c, j) in enumerate(cols):
            ax = axs[ri, ci]
            _frame(ax)
            if ci == 0:
                im = e0["img"][i]
                ax.imshow(im[0], cmap="gray") if im.shape[0] == 1 else ax.imshow(np.clip(im.transpose(1, 2, 0), 0, 1))
            elif ci == 1:
                ax.imshow(amean[i], cmap=blues, vmin=0, vmax=1)
            else:
                ax.imshow(exd[c]["samples"][i, j].astype(float), cmap=blues, vmin=0, vmax=1)
            if ri == 0:
                ax.set_title(title, fontsize=7, fontweight="normal", color=INK2)
    _save(fig, figdir, ds, "4_ejemplos")
    plt.show() if show else None
    plt.close(fig)


def fig_training(plt, rows, agg, ds, figdir, show):
    A = [agg[(ds, c)] for c in MAIN_ORDER + ABL_ORDER if (ds, c) in agg and agg[(ds, c)]["tag"] == ""]
    seen, A2 = set(), []
    for a in A:
        if a["config"] not in seen:
            seen.add(a["config"])
            A2.append(a)
    if not A2:
        return
    fig, axs = plt.subplots(1, 3, figsize=(16, 0.42 * len(A2) + 1.8))
    y = np.arange(len(A2))[::-1]
    for ax, (k, t) in zip(axs[:2], (("peak_mb", _T("Memoria pico de entrenamiento (MB)", "Peak training memory (MB)")),
                                    ("it_per_s", _T("Iteraciones por segundo", "Iterations per second")))):
        vals = [a.get(k) if _num(a.get(k)) else 0 for a in A2]
        if not any(vals):
            ax.text(0.5, 0.5, _T("no medido (sin GPU)", "not measured (no GPU)"), ha="center", va="center",
                    transform=ax.transAxes, color=MUTED)
        ax.barh(y, vals, color=[_color(a["config"]) for a in A2], height=0.62, edgecolor=SURF)
        ax.set_title(t, loc="left")
        ax.grid(axis="y", visible=False)
        for yi, v in zip(y, vals):
            ax.text(v, yi, f" {v:.0f}" if v >= 10 else f" {v:.1f}", va="center", fontsize=7.5, color=INK2)
    axs[0].set_yticks(y)
    axs[0].set_yticklabels([_flab(a["config"]) for a in A2])
    axs[1].set_yticks([])
    ax = axs[2]
    for r in rows:
        if r["dataset"] == ds and r["seed"] == 0 and r["tag"] == "" and r.get("val_hist") and r["config"] in CORE:
            h = np.array([[i, g] for i, g in r["val_hist"] if g is not None and math.isfinite(g)])
            if len(h):
                ax.plot(h[:, 0], h[:, 1], color=_color(r["config"]), lw=1.4, label=_flab(r["config"]))
    ax.set_xlabel(_T("iteración", "iteration"))
    ax.set_ylabel(_T("GED de validación (EMA)", "Validation GED (EMA)"))
    ax.set_title(_T("Curvas de validación (semilla 0)", "Validation curves (seed 0)"), loc="left")
    ax.legend(fontsize=7)
    fig.suptitle(_T(f"{_dsn(ds)}: costo de entrenamiento", f"{_dsn(ds)}: training cost"), x=0.01, ha="left",
                 fontweight="bold")
    fig.tight_layout()
    _save(fig, figdir, ds, "5_entrenamiento")
    plt.show() if show else None
    plt.close(fig)


def fig_ablation(plt, agg, ds, figdir, show):
    A = [agg[(ds, c)] for c in ABL_ORDER if (ds, c) in agg]
    if len(A) < 3:
        return
    fig, axs = plt.subplots(1, 3, figsize=(14, 0.45 * len(A) + 1.6), sharey=True)
    y = np.arange(len(A))[::-1]
    for ax, (k, t) in zip(axs, (("ged100", "GED 100 (↓)"), ("dice_fssn", "Dice (↑)"),
                                ("gmacs100", _T("GMACs (100 muestras)", "GMACs (100 samples)")))):
        vals = [a.get(k) if _num(a.get(k)) else 0 for a in A]
        ax.barh(y, vals, xerr=[a.get(k + "_sd") if a["n"] > 1 and _num(a.get(k + "_sd")) else 0 for a in A],
                color=[CAT[3] if a["config"] == REF else CAT[6] for a in A], height=0.62, edgecolor=SURF, capsize=2)
        for yi, v in zip(y, vals):
            ax.text(v, yi, f" {v:.3f}" if k != "gmacs100" else f" {v:.1f}", va="center", fontsize=7.5, color=INK2)
        ax.set_title(t, loc="left")
        ax.grid(axis="y", visible=False)
    axs[0].set_yticks(y)
    axs[0].set_yticklabels([_flab(a["config"]) for a in A])
    fig.suptitle(_T(f"{_dsn(ds)}: ¿dónde poner las cabezas?", f"{_dsn(ds)}: where to place the heads"), x=0.01,
                 ha="left", fontweight="bold")
    fig.tight_layout()
    _save(fig, figdir, ds, "6_ablaciones")
    plt.show() if show else None
    plt.close(fig)


MECH_COLORS = {REF: CAT[3], "cam_d0_shared": CAT[0], "cam_d0x4": CAT[6], "cam_dec_rev": CAT[1], "cam_dec_ch16": CAT[2]}
MECH_SHORT = {REF: "Caminito (nuestro)", "cam_d0_shared": "1 cabeza compartida en d0 (tipo DDP)",
              "cam_d0x4": "4 cabezas en d0", "cam_dec_rev": "orden inverso", "cam_dec_ch16": "cabezas de 16 canales"}
MECH_SHORT_EN = {REF: "Ours (coarse-to-fine decoder heads)", "cam_d0_shared": "1 shared head on d0 (DDP-like)",
                 "cam_d0x4": "4 heads, all on d0", "cam_dec_rev": "reversed order (fine-to-coarse)",
                 "cam_dec_ch16": "16-channel heads"}


def fig_mechanism(plt, agg, ds, figdir, show, kstar=None):
    """GED(100) contra GMACs (100 muestras) para el caminito y sus controles, barriendo k = 1, 2, 4, 8. La k se
    escribe solo en nuestra línea: en todas, k crece de izquierda a derecha (más pasos = más costo)."""
    meths = [m for m in [REF] + MECH_COMPARE if any((ds, _cfg_k(m, k)) in agg for k in CAM_KS)]
    if len(meths) < 2:
        return
    fig, ax = plt.subplots(figsize=(8.6, 5.4))
    texts, xy, lines = [], [], []
    for m in meths:
        pts = [(k, agg[(ds, _cfg_k(m, k))]) for k in CAM_KS if (ds, _cfg_k(m, k)) in agg]
        pts = [(k, a) for k, a in pts if _num(a.get("gmacs100")) and _num(a.get("ged100"))]
        if not pts:
            continue
        col = MECH_COLORS.get(m, CAT[7])
        top = m == REF  # el nuestro siempre encima
        xs, ys = [a["gmacs100"] for _, a in pts], [a["ged100"] for _, a in pts]
        ax.plot(xs, ys, color=col, lw=2.4 if top else 1.6, alpha=0.95 if top else 0.8, zorder=4 if top else 2,
                label=(MECH_SHORT_EN if _en() else MECH_SHORT).get(m, m))
        lines.append((xs, ys))
        for k, a in pts:
            star = top and kstar is not None and k == kstar
            ax.errorbar(a["gmacs100"], a["ged100"], yerr=a.get("ged100_sd") if a["n"] > 1 else None,
                        fmt="*" if star else "o", ms=13 if star else 6, color=col, mec=SURF, mew=1.0, capsize=2,
                        zorder=5 if top else 3)
            xy.append((a["gmacs100"], a["ged100"]))
            e = a.get("ged100_sd") if a["n"] > 1 else None
            if _num(e) and e > 0:
                lines.append(([a["gmacs100"]] * 2, [a["ged100"] - e, a["ged100"] + e]))
            if top:
                texts.append(ax.annotate(f"k={k}", (a["gmacs100"], a["ged100"]), textcoords="offset points",
                                         xytext=(4, 4), fontsize=7.5, color=INK2))
    for c in ("flowssn_T10", "flowssn", "fm"):  # referencias
        a = agg.get((ds, c))
        if a and _num(a.get("gmacs100")) and _num(a.get("ged100")):
            ax.scatter([a["gmacs100"]], [a["ged100"]], s=30, color=MUTED, zorder=2)
            xy.append((a["gmacs100"], a["ged100"]))
            texts.append(ax.annotate(_short(a), (a["gmacs100"], a["ged100"]), textcoords="offset points",
                                     xytext=(4, -10), fontsize=7, color=MUTED))
    ax.set_xscale("log")
    ax.set_xlabel(_T("GMACs por imagen para 100 muestras (log); en cada línea, k = 1, 2, 4, 8 de izquierda a derecha",
                     "GMACs per image for 100 samples (log scale); along each line, k = 1, 2, 4, 8 from left to right"))
    ax.set_ylabel(_T("GED con 100 muestras (↓)", "GED with 100 samples (lower is better)"))
    ax.set_title(_T(f"{_dsn(ds)}: ¿importa que el tiempo vaya con la profundidad?",
                    f"{_dsn(ds)}: mechanism controls (same trunk, heads and training)"), loc="left")
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    _declutter(ax, texts, xy, lines)
    _save(fig, figdir, ds, "7_mecanismo")
    plt.show() if show else None
    plt.close(fig)


def _guess_amp(gpu):
    if not gpu:
        return "?"
    if gpu == "CPU":
        return "float32"
    return "float16" if any(k in gpu for k in ("T4", "V100", "P100", "K80")) else "bfloat16"


def _hw_text(rows):
    runs = {}
    for r in rows:
        if r["tag"] != "":
            continue
        g = r.get("gpu") or "?"
        key = (g, r.get("amp") or _guess_amp(g))
        runs[key] = runs.get(key, 0) + 1
    parts = [f"{g} ({a}): {n}" for (g, a), n in sorted(runs.items(), key=lambda x: -x[1])]
    txt = "**Hardware.** Corridas por GPU y precisión mixta usada: " + "; ".join(parts) + "."
    iso = sorted({r.get("cost_gpu") for r in rows if r.get("cost_src") == "aislado" and r.get("cost_gpu")})
    if iso:
        txt += (f" Los costos (latencia, it/s y memoria) se midieron aparte y de forma aislada (un solo proceso en la "
                f"GPU) en {', '.join(iso)}: latencia por imagen con lotes de 16 imágenes (mediana de varias "
                "repeticiones, tras un calentamiento con las mismas formas); it/s promediando 25 pasos de "
                "entrenamiento tras 8 de calentamiento, con el mismo paso que el entrenamiento real.")
    else:
        txt += " Los costos se tomaron de cada corrida."
    if any(r.get("concurrent") for r in rows):
        txt += (" Para aprovechar la GPU, varios entrenamientos corrieron al mismo tiempo en procesos separados; "
                "eso solo cambia el tiempo de reloj, no el procedimiento.")
    return txt


def write_protocol(rows, outdir):
    """Borrador de la sección 'Experimental setup' con los valores realmente usados (sacados de las corridas)."""
    if not rows:
        return
    cfgs = {}
    for r in rows:
        try:
            with open(os.path.join(r["path"], "config.json")) as f:
                cfgs.setdefault(r["dataset"], json.load(f))
        except Exception:  # noqa: BLE001
            pass
    any_cfg = next(iter(cfgs.values()), {})
    seeds = sorted({r["seed"] for r in rows if r["config"] == REF})
    L = ["# Protocolo experimental (borrador para la sección de métodos)\n",
         "**Datos.** "]
    for ds, c in cfgs.items():
        m = c.get("data_meta", {})
        L.append(f"- {DS_NAMES.get(ds, ds)}: {m.get('source', '')}. Particiones {m.get('sizes', {})}; "
                 f"hasta {m.get('Amax', '?')} anotadores por imagen; {m.get('H', '?')}×{m.get('W', '?')} píxeles; "
                 f"aumentos `{m.get('aug', '')}`.")
    L += ["", f"**Arquitectura común.** Todos los métodos comparten el mismo tronco U-Net (canales base "
              f"{any_cfg.get('base')}, multiplicadores {any_cfg.get('mults')}, {any_cfg.get('nres')} bloques residuales "
              "pre-activación por nivel, GroupNorm + SiLU). Caminito: una cabeza (2 convoluciones 3×3 de "
              f"{any_cfg.get('Ch')} canales) por sitio del cuello y del decoder; cada cabeza predice x̂1 y da un paso "
              "de Euler del flujo lineal ruido→máscara (BCE con interpolante, una cabeza por intervalo de tiempo). "
              f"FM estándar: la misma U-Net con el estado y t como entradas, iterada T pasos. Flow-SSN: prior "
              f"N(loc(x), {any_cfg.get('base_std')}) con el tronco y red de flujo con {any_cfg.get('flow_ch')} canales, "
              f"multiplicadores {any_cfg.get('flow_mults')} y atención en el cuello (campo categórico, Euler). SSN: "
              f"rango {any_cfg.get('ssn_rank')}, {any_cfg.get('ssn_mc')} muestras MC y {100 * float(any_cfg.get('ssn_warm', 0)):.0f}% "
              f"inicial entrenando solo la media; antitético en las muestras MC y 3 capas 1×1 de recombinación como el "
              f"SSN de LIDC; varianza inicial pequeña (log-diag {any_cfg.get('ssn_logd_init')}, factor ×"
              f"{any_cfg.get('ssn_fac_scale')}) para que arranque casi determinista. Prob. U-Net: z de dimensión "
              f"{any_cfg.get('zdim')}, β = {any_cfg.get('beta')}.",
          "", f"**Entrenamiento.** AdamW (lr {any_cfg.get('lr')}, weight decay {any_cfg.get('wd')}), calentamiento lineal "
              f"y decaimiento coseno, lote {any_cfg.get('bs')}, recorte de gradiente {any_cfg.get('clip')}, precisión "
              f"mixta, EMA {any_cfg.get('ema')}. Iteraciones: "
              + ", ".join(f"{DS_NAMES.get(ds, ds)} {c.get('iters')}" for ds, c in cfgs.items())
              + f". Se valida el EMA cada pocas miles de iteraciones con GED de {any_cfg.get('val_S')} muestras sobre "
              f"{any_cfg.get('val_images')} imágenes de validación y se usa el mejor punto (como Flow-SSN). "
              f"Semillas: {seeds}.",
          "", "**Evaluación.** Conjunto de prueba completo, 16 y 100 muestras por imagen. GED con d = 1 − IoU "
              "(vacío–vacío = 0), promediando sobre todos los pares (incluida la diagonal); HM-IoU rectangular "
              "(Flow-SSN) y replicado (Kohl et al.); Dice entre la mayoría estricta de las muestras y la de los "
              "anotadores, por imagen (protocolo Flow-SSN); Dice esperado muestra–anotador; NCC entre p(1−p) del "
              "modelo y ȳ(1−ȳ) de los anotadores; ECE (10 intervalos, píxeles con p > 0 o ȳ > 0) y Brier contra la "
              "etiqueta suave ȳ. FM se evalúa con T ∈ {1, 2, 4, 8, 16}; Flow-SSN con T ∈ {10, 50}; el caminito con "
              f"{', '.join(str(k) for k in CAM_KS[:-1])} y {CAM_KS[-1]} subpasos por cabeza (k elegido por GED de "
              "validación). Costo: MACs contados con ganchos en convoluciones, capas lineales y atención; latencia "
              "medida en GPU con 16 imágenes.",
          "", _hw_text(rows),
          "", "**Estadística.** Media ± desviación entre semillas. Comparaciones pareadas por imagen (promediando "
              "semillas comunes): IC 95% por bootstrap (2000 remuestreos) y Wilcoxon de rangos con signo con "
              f"corrección de Holm por dataset y métrica. No inferioridad: límite superior del IC de ΔGED < {NONINF_MARGIN} "
              f"(se reporta también con {' y '.join(str(m) for m in NONINF_STRICT)} como análisis de sensibilidad)."]
    if any(r["method"] in MECH_METHODS for r in rows):
        L += ["", "**Controles del mecanismo.** Con el mismo tronco, la misma cabeza (2 convoluciones 3×3) y el mismo "
                  "entrenamiento por tramos de tiempo que el caminito: (i) una sola cabeza compartida por todos los "
                  "tramos, leyendo las features finales del decoder y condicionada en t (como el decodificador ligero "
                  "iterado de DDP); (ii) una cabeza por tramo, todas sobre las features finales; (iii) los mismos sitios "
                  "del caminito en orden inverso (fino→grueso). Se comparan con el mismo número de subpasos k y a igual "
                  f"cómputo. Regla fijada de antemano: misma calidad si el IC 95% de ΔGED(100) cae dentro de "
                  f"±{EQUIV_MARGIN}; mejor/peor si el IC no cruza 0 y p(Holm) < 0.05."]
    if any(r.get("val_ged_T") for r in rows):
        L += ["", "**Pasos de los rivales iterados (v2.5).** Para FM y Flow-SSN, el número de pasos de inferencia T se "
                  "elige con la misma regla que los subpasos del caminito: el menor GED de validación promedio entre "
                  f"semillas ({any_cfg.get('val_S')} muestras, {any_cfg.get('val_images')} imágenes de validación; "
                  "empate: el T menor), entre los T evaluados en la prueba (FM: 1, 2, 4, 8 y 16; Flow-SSN: 10 y 50). "
                  "FM con T distinto de 8 se evaluó en la prueba solo con 16 muestras, así que esa comparación es en "
                  "GED(16)."]
    L += ["", "**Dependencia entre imágenes (v2.5).** Como varios cortes o recortes de prueba vienen del mismo "
              "paciente, las comparaciones principales se repiten con bootstrap por grupos (paciente en los recortes "
              "HPU e IMA++; serie de TC, o paciente si el archivo lo trae, en LIDC; para REFUGE no hay identificadores de "
              "paciente disponibles), "
              "Wilcoxon sobre la media por grupo y las mismas familias de Holm, y con un bootstrap jerárquico que además "
              "remuestrea las semillas de cada método."]
    with open(os.path.join(outdir, "protocolo.md"), "w") as f:
        f.write("\n".join(L) + "\n")


def show_datasets(paths, outdir=None, show=True, n=6, seed=0):
    """Vista rápida de cada dataset ya procesado: imágenes de prueba con el promedio de los anotadores encima.
    Sirve para confirmar que los recortes y las máscaras están bien antes de gastar horas de GPU."""
    plt = _style()
    from matplotlib.colors import LinearSegmentedColormap
    reds = LinearSegmentedColormap.from_list("r", [(1, 0.2, 0.1, 0.0), (1, 0.2, 0.1, 0.85)])
    names = list(paths)
    if not names:
        return
    fig, axs = plt.subplots(len(names), n, figsize=(1.9 * n, 2.1 * len(names)))
    axs = np.atleast_2d(axs)
    for ri, nm in enumerate(names):
        with np.load(paths[nm]) as z:
            m = json.loads(str(z["meta"]))
            X, a, nr = z["x_te"], np.unpackbits(z["a_te"], axis=-1, count=int(m["W"])), z["n_te"]
        rng = np.random.RandomState(seed)
        idx = rng.choice(len(X), min(n, len(X)), replace=False)
        for ci, i in enumerate(idx):
            ax = axs[ri, ci]
            _frame(ax)
            im = X[i].astype(np.float32)
            im = im / 255.0 if X.dtype == np.uint8 else (im - im.min()) / (im.max() - im.min() + 1e-6)
            ax.imshow(im[0], cmap="gray") if im.shape[0] == 1 else ax.imshow(im.transpose(1, 2, 0))
            ax.imshow(a[i, :nr[i]].mean(0), cmap=reds, vmin=0, vmax=1)
            if ci == 0:
                ax.set_ylabel(f"{DS_NAMES.get(nm, nm)}\n({m['sizes']['te']} de prueba)", fontsize=8)
            ax.set_title(f"{int(nr[i])} anotadores", fontsize=7, color=INK2)
    fig.suptitle("Datos procesados (rojo = fracción de anotadores que marcan el píxel)", x=0.01, ha="left",
                 fontweight="bold")
    fig.tight_layout()
    if outdir:
        os.makedirs(outdir, exist_ok=True)
        fig.savefig(os.path.join(outdir, "datasets.png"), dpi=130, bbox_inches="tight")
    plt.show() if show else None
    plt.close(fig)


# Minutos aproximados por entrenamiento (incluye evaluación) en una GPU rápida (RTX PRO 6000 / H100) con preset "paper".
_MIN_PRIOR = {"lidc": 22, "lidc_hpu": 22, "refuge": 9, "ima": 12, "synth": 3}
_METHOD_FACTOR = {"flowssn": 1.6, "prob_unet": 2.2, "fm": 1.4, "ssn": 1.1, "cam_dec_local": 1.1,
                  "cam_d0_shared": 1.15, "cam_d0x4": 1.2, "cam_dec_rev": 1.0, "cam_dec_ch16": 0.95,
                  "cam_dec_2x": 2.0, "flowssn_2x": 3.2, "fm_2x": 2.8}
_GPU_FACTOR = (("H100", 0.8), ("RTX PRO 6000", 1.0), ("A100", 1.3), ("L4", 3.0), ("T4", 8.0), ("V100", 2.5))


# (v2.5) Costo de elegir T en validación como fracción de la evaluación principal de prueba de la misma corrida:
# (imágenes de validación usadas × 16 muestras × ΣT) / (imágenes de prueba × 100 muestras × T principal), por 1.5 de
# margen. FM: ΣT = 1+2+4+8+16 = 31 contra T = 8; Flow-SSN: ΣT = 10+50 = 60 contra T = 50.
_VAL_T_FRAC = {("fm", "lidc"): 0.17, ("fm", "lidc_hpu"): 0.24, ("fm", "refuge"): 0.9, ("fm", "ima"): 0.5,
               ("flowssn", "lidc"): 0.05, ("flowssn", "lidc_hpu"): 0.08, ("flowssn", "refuge"): 0.3,
               ("flowssn", "ima"): 0.15}


def estimate_hours(root, queue, preset="paper", extra=None):
    """Horas que faltan si los experimentos corrieran UNO a la vez en esta GPU. Usa, en este orden: tiempos ya medidos
    en esta GPU, el banco de costos de esta GPU o un estimado a priori. En paralelo (celda 🚀) tarda menos; ahí se
    ve el ritmo real."""
    rows = collect(root, isolated_costs=False) if os.path.isdir(os.path.join(root, "runs")) else []
    gname, cuda = gpu_name(), DEV.type == "cuda"
    meas = {}
    for r in rows:  # solo tiempos medidos en ESTE tipo de GPU y sin otros procesos compartiéndola
        if (r["tag"] == "" and r.get("gpu") == gname and not r.get("concurrent") and _num(r.get("train_min"))
                and _num(r.get("eval_min"))):
            meas.setdefault((r["dataset"], r["method"]), []).append(r["train_min"] + r["eval_min"])
    bench = {ds: (b.get("methods") or {}) for ds, b in load_bench(root).get(gpu_tag(), {}).items()}
    sib = {"lidc": "lidc_hpu", "lidc_hpu": "lidc"}  # mismas imágenes 128x128 e iteraciones: sirve de referencia
    for (d0, m0), v in list(meas.items()):
        if sib.get(d0) and (sib[d0], m0) not in meas:
            meas[(sib[d0], m0)] = v
    for d0, b in list(bench.items()):
        if sib.get(d0) and sib[d0] not in bench:
            bench[sib[d0]] = b
    gf = next((f for k, f in _GPU_FACTOR if k in gname), 2.0 if cuda else 100.0)
    scale = {"paper": 1.0, "piloto": 0.36, "prueba": 0.05}.get(preset, 1.0)
    ev_meas = {}
    for r in rows:  # minutos de evaluación por variante, medidos en esta GPU
        if r.get("gpu") == gname and _num(r.get("eval_min")):
            ev_meas.setdefault((r["dataset"], r["method"]), []).append(r["eval_min"])
    tot, n_left, n_eval, src = 0.0, 0, 0, set()
    for ds, m, s in queue:
        st, _ = run_state(root, ds, m, s, preset, extra)
        if st == "hecho":
            continue
        if is_trained(root, ds, m, s, preset, extra):  # ya entrenado: solo faltan variantes de inferencia (p. ej. k=8)
            n_eval += 1
            cfg = make_cfg(m, ds, s, preset, extra)
            rdir = run_dir_of(root, cfg)
            n_miss = sum(not os.path.exists(os.path.join(rdir, f"results{v['tag']}.json")) for v in eval_variants(cfg))
            per = (float(np.max(ev_meas[(ds, m)])) * 2.0 if (ds, m) in ev_meas  # k=8 cuesta ≈ el doble que k=4
                   else 0.15 * _MIN_PRIOR.get(ds, 15) * gf * scale)
            tot += n_miss * per + 1.0 * scale  # (+ validación con el k nuevo y carga de datos)
            if _val_T_missing(rdir, cfg):  # (v2.5) GED de validación con cada T: una fracción de la evaluación principal
                frac_T = _VAL_T_FRAC.get((cfg["model"], ds), 0.5)
                tot += (frac_T * float(np.max(ev_meas[(ds, m)])) if (ds, m) in ev_meas
                        else 0.1 * _MIN_PRIOR.get(ds, 15) * gf * scale)
            continue
        n_left += 1
        frac = 1.0
        try:
            with open(os.path.join(root, "runs", ds, f"{m}_s{s}", "progress.json")) as f:
                pj = json.load(f)
            frac = 0.2 + 0.8 * max(0.0, 1 - int(pj["it"]) / max(1, int(pj["iters"])))
        except Exception:  # noqa: BLE001
            pass
        its = bench.get(ds, {}).get(m, {}).get("train", {}).get("it_per_s")
        if (ds, m) in meas:
            tot += frac * float(np.mean(meas[(ds, m)]))
            src.add("tiempos medidos")
        elif its:
            tot += frac * int(make_cfg(m, ds, s, preset, extra)["iters"]) / its / 60 * 1.25
            src.add("costos medidos en esta GPU")
        else:
            tot += frac * _MIN_PRIOR.get(ds, 15) * _METHOD_FACTOR.get(m, 1.0) * gf * scale
            src.add("estimado a priori")
    h = tot / 60
    rate = colab_rate() if cuda else None
    print(f"Faltan {n_left} entrenamientos" + (f" y {n_eval} re-evaluaciones sin reentrenar" if n_eval else "")
          + f" ≈ {h:.1f} h si corrieran uno a la vez en esta GPU ({gname})"
          + (f", ≈ {h * rate:.0f} unidades de Colab" if rate and (n_left or n_eval) else "")
          + (f" — {', '.join(sorted(src))}" if src else ""))
    if (n_left or n_eval) and cuda:
        print("   La celda 🚀 corre varios a la vez para llenar la GPU, así que suele tardar menos; ahí se ve el ritmo "
              "real y cuánto falta.")
    return h


def analyze(root, show=False, figs_en=True, data_dir=None):
    """Tablas (Markdown, CSV, LaTeX), comparaciones pareadas, veredicto de claims y figuras en <root>/analisis.
    Se puede correr en cualquier momento, con los resultados que haya. figs_en: además, las figuras en inglés para
    el paper en <root>/analisis/figs_en (PNG a 200 dpi y PDF). data_dir (v2.5): carpeta con grupos_<ds>.npz (de
    prepare_groups) para el bootstrap por paciente o serie; sin ella, ese análisis usa cada imagen como su grupo."""
    rows = collect(root)
    outdir = os.path.join(root, "analisis")
    figdir = os.path.join(outdir, "figs")
    os.makedirs(figdir, exist_ok=True)
    if not rows:
        print("Todavía no hay resultados.")
        return None
    agg = aggregate(rows)
    tests = paired_tests(rows)
    best_refs = best_k_refs(rows)
    alt = {ds: c for ds, c in best_refs.items() if c != REF}
    tests_best = paired_tests(rows, ref_by_ds=alt) if alt else []
    tests_best = [t for t in tests_best if t["ref"] != REF]
    write_tables(root, agg, tests, outdir, best_refs, tests_best)
    write_protocol(rows, outdir)
    mech = {}
    try:
        mech = mechanism(rows, agg, best_refs)
        if mech:
            mechanism_md(mech, agg, outdir)
    except Exception as e:  # noqa: BLE001 — el resto del análisis sigue aunque esto falle
        print(f"(no pude analizar los controles del mecanismo: {e!r})")
        mech = {}
    budget_lines = None
    try:
        budget = budget_check(rows)
        if budget:
            budget_lines = budget_md(budget, outdir)
    except Exception as e:  # noqa: BLE001
        print(f"(no pude analizar el control de presupuesto doble: {e!r})")
    scheme, scheme_lines = {}, None
    try:
        scheme, scheme_tab = best_scheme_refs(rows)
        if any(m != REF for ds in scheme_tab for _, m, _, _ in scheme_tab[ds]):  # hay corridas locales con validación
            tests_sch = paired_tests(rows, ref_by_ds=scheme)
            scheme_lines = scheme_md(scheme, scheme_tab, agg, tests_sch, outdir)
            with open(os.path.join(outdir, "pruebas_secundario.json"), "w") as f:
                json.dump(tests_sch, f, indent=1)
    except Exception as e:  # noqa: BLE001
        print(f"(no pude hacer el análisis secundario del entrenamiento: {e!r})")
    tests_k = [t for t in tests + tests_best if t["ref"] == best_refs.get(t["dataset"], REF)]
    T_sel, T_lines = {}, None
    try:  # (v2.5) FM y Flow-SSN con el T elegido en validación
        T_sel, T_tab = best_T_refs(rows)
        if T_tab:
            T_lines = baselines_T_md(agg, best_refs, tests_k, T_sel, T_tab, outdir)
    except Exception as e:  # noqa: BLE001
        print(f"(no pude elegir T de FM y Flow-SSN en validación: {e!r})")
    groups, group_lines, gtests = {}, None, []
    try:  # (v2.5) bootstrap por paciente o serie
        groups = {ds: g for ds in {r["dataset"] for r in rows} if (g := load_groups(data_dir, ds))}
        gtests = grouped_tests(rows, groups, best_refs, mech)
        if gtests:
            group_lines = grouped_md(gtests, tests_k, groups, outdir, T_sel, mech)
            with open(os.path.join(outdir, "pruebas_grupos.json"), "w") as f:
                json.dump(gtests, f, indent=1, default=_json_default)
    except Exception as e:  # noqa: BLE001
        print(f"(no pude hacer el análisis por grupos: {e!r})")
    txt = claims(agg, tests, outdir, best_refs, tests_best, mech, budget_lines, scheme_lines, T_lines, group_lines)
    with open(os.path.join(outdir, "pruebas_pareadas.json"), "w") as f:
        json.dump(tests + tests_best, f, indent=1)
    if mech:
        with open(os.path.join(outdir, "pruebas_mecanismo.json"), "w") as f:
            json.dump({ds: dict(M, decision={m: (t or {}).get("clase") for m, t in M["decision"].items()})
                       for ds, M in mech.items()}, f, indent=1)
    plt = _style()
    draw_figures(plt, rows, agg, best_refs, figdir, show)
    if figs_en:  # las mismas figuras en inglés para el paper (PNG y PDF), sin mostrarlas
        figdir_en = os.path.join(outdir, "figs_en")
        os.makedirs(figdir_en, exist_ok=True)
        _FIG_LANG[0] = "en"
        try:
            draw_figures(plt, rows, agg, best_refs, figdir_en, False)
        finally:
            _FIG_LANG[0] = "es"
    sus = [f"{r['dataset']}/{r['config']}/s{r['seed']}" for r in rows if r.get("rescues")]
    if sus:
        print("Aviso: estas corridas tuvieron inestabilidad numérica y se rescataron (revisa su log):", ", ".join(sus))
    print(f"Listo: {outdir} (claims.md, tablas.md, comparaciones.md, protocolo.md, tabla_paper.tex, agregado.csv, figs/"
          + (", figs_en/" if figs_en else "")
          + (", mecanismo.md, tabla_mecanismo.tex" if mech else "") + (", presupuesto.md" if budget_lines else "")
          + (", secundario_entrenamiento.md" if scheme_lines else "") + (", pasos_baselines.md" if T_lines else "")
          + (", estadistica_grupos.md" if group_lines else "") + ")")
    if gtests and not groups:
        print("ℹ️ Sin grupos de paciente o serie (celda 👥): estadistica_grupos.md usa cada imagen como su grupo.")
    return dict(rows=rows, agg=agg, tests=tests, claims=txt, outdir=outdir, mech=mech, best_refs=best_refs,
                scheme=scheme, T_sel=T_sel, groups=groups, gtests=gtests)


# ---------------------------------------------------------------- figura cualitativa (v2.5)
def qual_pick(A, nr, n=4, min_px=16, qs=(0.3, 0.6, 0.8, 0.95)):
    """Imágenes de prueba para la figura cualitativa, elegidas SOLO con las anotaciones (nunca con las salidas de los
    modelos): entre las imágenes cuya unión de anotaciones tiene al menos `min_px` píxeles, las que están en los
    percentiles `qs` del desacuerdo entre anotadores (promedio de 1 − IoU entre pares, como el término d_YY del GED).
    Devuelve (índices, desacuerdo de cada uno)."""
    A = np.asarray(A).astype(bool)
    nr = np.asarray(nr).astype(int)
    dis, ok = np.zeros(len(nr)), np.zeros(len(nr), bool)
    for i in range(len(nr)):
        m = A[i, :nr[i]].reshape(nr[i], -1)
        if nr[i] < 2 or m.any(0).sum() < min_px:
            continue
        inter = m[:, None, :] & m[None, :, :]
        union = m[:, None, :] | m[None, :, :]
        iou = np.where(union.sum(-1) > 0, inter.sum(-1) / np.maximum(union.sum(-1), 1), 1.0)
        dis[i], ok[i] = float((1 - iou)[np.triu_indices(nr[i], 1)].mean()), True
    cand = np.flatnonzero(ok & (dis > 0))
    if len(cand) == 0:
        cand = np.flatnonzero(ok) if ok.any() else np.arange(len(nr))
    order = cand[np.argsort(dis[cand], kind="stable")]
    picks = []
    for q in qs[:n]:
        i = int(order[int(round(q * (len(order) - 1)))])
        if i not in picks:
            picks.append(i)
    return picks, [float(dis[i]) for i in picks]


def _load_run_model(path, data):
    with open(os.path.join(path, "config.json")) as f:
        c = json.load(f)
    model = build_model(c, data.C).to(DEV)
    best = torch.load(os.path.join(path, "best.pt"), map_location=DEV, weights_only=False)
    model.load_state_dict(best["model"])
    return model.eval(), c


def fig_qualitative(root, data_paths=None, data_dir=None, datasets=None, seed=0, n_images=4, n_show=3, S=16,
                    show=False, log=print):
    """(v2.5) Figura cualitativa por dataset: imagen | promedio de los anotadores | el caminito con su k elegido en
    validación (n_show muestras y el promedio de S) | Flow-SSN con su T elegido en validación (igual). Usa el best.pt
    de la semilla `seed`, sin reentrenar nada. Las imágenes se eligen solo con las anotaciones (qual_pick). Guarda
    figs/<ds>_8_cualitativa.png, figs_en/<ds>_8_qualitative.png y .pdf, y analisis/cualitativa.md con la regla y los
    índices. Funciona con GPU o CPU (en CPU tarda unos minutos)."""
    rows = collect(root, isolated_costs=False)
    if not rows:
        log("Todavía no hay resultados.")
        return {}
    best_refs = best_k_refs(rows)
    _, T_tab = best_T_refs(rows)
    outdir = os.path.join(root, "analisis")
    figdirs = {"es": os.path.join(outdir, "figs"), "en": os.path.join(outdir, "figs_en")}
    for d in figdirs.values():
        os.makedirs(d, exist_ok=True)
    plt = _style()
    from matplotlib.colors import LinearSegmentedColormap
    blues = LinearSegmentedColormap.from_list("b", [SURF, "#cde2fb", "#6da7ec", "#2a78d6", "#104281"])
    run_of = {(r["dataset"], r["config"], r["seed"]): r["path"] for r in rows}
    dss = datasets or _ds_sorted({r["dataset"] for r in rows if r["config"] == REF})
    md = ["# Figura cualitativa (v2.5)\n",
          f"Semilla {seed} (su best.pt). Imágenes elegidas solo con las anotaciones, sin mirar a los modelos: entre las "
          "imágenes de prueba con al menos 16 píxeles anotados por alguien, las de los percentiles 30, 60, 80 y 95 del "
          "desacuerdo entre anotadores (promedio de 1 − IoU entre pares). Cada modelo dibuja "
          f"{S} muestras con la misma semilla aleatoria; se muestran {n_show} y su promedio.\n"]
    out = {}
    for ds in dss:
        pc, pf = run_of.get((ds, REF, seed)), run_of.get((ds, "flowssn", seed))
        npz = (data_paths or {}).get(ds) or (os.path.join(data_dir, f"{ds}.npz") if data_dir else None)
        if not pc or not pf:
            log(f"ℹ️ {ds}: falta la corrida del caminito o de Flow-SSN con semilla {seed}; sin figura.")
            continue
        if not npz or not os.path.exists(npz):
            log(f"ℹ️ {ds}: no encontré los datos ({npz}); sin figura.")
            continue
        t0 = time.time()
        try:
            data = Data(npz)
            X, A, NR, _ = data.split("te")
            A_np, nr_np = A.cpu().numpy().astype(bool), NR.cpu().numpy()
            idx, dis = qual_pick(A_np, nr_np, n_images)
            kstar = _split_k(best_refs.get(ds, REF))[1] or 1
            tb = T_tab.get((ds, "flowssn")) or {}
            img = data.norm(X[idx])
            samples = {}
            for key, path, T, k in (("cam", pc, None, kstar), ("fssn", pf, tb.get("T"), None)):
                model, c = _load_run_model(path, data)
                if key == "fssn" and T is None:
                    T = int(c.get("flow_T", 50))
                gen = torch.Generator(device=DEV).manual_seed(1234)
                _FORCE_FP32[0] = False
                with torch.no_grad():
                    try:
                        M, _, _ = sample_masks(model, c, img, S, gen, T, k)
                    except FloatingPointError:
                        _FORCE_FP32[0] = True
                        gen = torch.Generator(device=DEV).manual_seed(1234)
                        M, _, _ = sample_masks(model, c, img, S, gen, T, k)
                samples[key] = (M.cpu().numpy().astype(bool), T if key == "fssn" else k)
                del model
            _FORCE_FP32[0] = False
            ximg = X[idx].float().cpu().numpy()
            amean = np.stack([A_np[i, :nr_np[i]].mean(0) for i in idx])
            for lang in ("es", "en"):
                _FIG_LANG[0] = lang
                try:
                    kc, Tf = samples["cam"][1], samples["fssn"][1]
                    nm_c = _T(f"Caminito (k={kc})", f"Ours (k={kc})")
                    nm_f = f"Flow-SSN (T={Tf})"
                    cols = [(_T("Imagen", "Image"), "img", None), (_T("Anotadores\n(promedio)", "Annotators\n(mean)"),
                                                                   "ann", None)]
                    for key, nm in (("cam", nm_c), ("fssn", nm_f)):
                        cols += [(nm + _T(f"\nmuestra {j + 1}", f"\nsample {j + 1}"), key, j) for j in range(n_show)]
                        cols.append((nm + _T(f"\npromedio de {S}", f"\nmean of {S}"), key, "mean"))
                    fig, axs = plt.subplots(len(idx), len(cols), figsize=(1.3 * len(cols), 1.42 * len(idx)))
                    axs = np.atleast_2d(axs)
                    for ri in range(len(idx)):
                        for ci, (title, key, j) in enumerate(cols):
                            ax = axs[ri, ci]
                            _frame(ax)
                            ax.set_xticks([])
                            ax.set_yticks([])
                            if key == "img":
                                im = ximg[ri]
                                (ax.imshow(im[0], cmap="gray") if im.shape[0] == 1
                                 else ax.imshow(np.clip(im.transpose(1, 2, 0), 0, 1)))
                            elif key == "ann":
                                ax.imshow(amean[ri], cmap=blues, vmin=0, vmax=1)
                            else:
                                Mk = samples[key][0][ri]
                                ax.imshow(Mk.mean(0) if j == "mean" else Mk[j].astype(float), cmap=blues, vmin=0, vmax=1)
                            if ri == 0:
                                ax.set_title(title, fontsize=6.5, fontweight="normal", color=INK2)
                    fig.tight_layout(pad=0.3)
                    _save(fig, figdirs[lang], ds, "8_cualitativa")
                    if show and lang == "es":
                        plt.show()
                    plt.close(fig)
                finally:
                    _FIG_LANG[0] = "es"
            md += [f"\n## {DS_NAMES.get(ds, ds)}\n",
                   f"- Caminito con k = {samples['cam'][1]} (elegido en validación); Flow-SSN con T = {samples['fssn'][1]}"
                   + (" (elegido en validación)." if tb.get("T") else " (su T principal; falta val_T.json)."),
                   "- Índices de prueba (en el orden del .npz): " + ", ".join(str(i) for i in idx)
                   + "; desacuerdo entre anotadores: " + ", ".join(f"{d:.2f}" for d in dis) + "."]
            out[ds] = dict(idx=idx, dis=dis, k=samples["cam"][1], T=samples["fssn"][1])
            log(f"✅ {ds}: figura cualitativa lista ({time.time() - t0:.0f} s)")
            del data
        except Exception as e:  # noqa: BLE001
            log(f"⚠️ {ds}: no pude hacer la figura cualitativa: {e!r}")
        finally:
            _FORCE_FP32[0] = False
            if DEV.type == "cuda":
                torch.cuda.empty_cache()
    if out:
        with open(os.path.join(outdir, "cualitativa.md"), "w") as f:
            f.write("\n".join(md) + "\n")
    return out


def draw_figures(plt, rows, agg, best_refs, figdir, show=False):
    """Todas las figuras de cada dataset en figdir, en el idioma de _FIG_LANG. Una figura que falle no detiene las
    demás."""
    for ds in _ds_sorted({r["dataset"] for r in rows}):
        ours = best_refs.get(ds)
        ks = _split_k(ours)[1] if ours else None
        for fn in (lambda: fig_pareto(plt, agg, ds, figdir, show, ours), lambda: fig_metrics(plt, agg, ds, figdir, show, ours),
                   lambda: fig_anytime(plt, agg, ds, figdir, show), lambda: fig_examples(plt, rows, ds, figdir, show),
                   lambda: fig_training(plt, rows, agg, ds, figdir, show), lambda: fig_ablation(plt, agg, ds, figdir, show),
                   lambda: fig_mechanism(plt, agg, ds, figdir, show, ks)):
            try:
                fn()
            except Exception as e:  # noqa: BLE001
                print(f"(no pude dibujar una figura de {ds}" + (" en inglés" if _en() else "") + f": {e!r})")


# ============================================================================ costo del Flow-SSN oficial (tabla 6)
FLOWSSN_REPO = "https://github.com/biomedia-mira/flow-ssn"
FLOWSSN_COMMIT = "2ee24febf65cc48c74c1a439ed197c7b92ea721c"  # el revisado el 22 de octubre de 2026 (main ese día)
FLOWSSN_TABLE6 = {50: 51e9, 250: 207e9}  # tabla 6 de Flow-SSN (arXiv 2507.18838): "FLOPS" por muestra en LIDC-IDRI
# Configuración de LIDC de su scripts/run_continuous_lidc.sh en ese commit (solo se usa si el script no se puede leer)
FLOWSSN_LIDC_FALLBACK = {
    "flow": dict(input_shape=(2, 128, 128), model_channels=16, out_channels=2, num_res_blocks=1,
                 attention_resolutions=[0], dropout=0.1, channel_mult=[1, 1, 1], num_heads=1, num_head_channels=16),
    "base": dict(input_shape=(1, 128, 128), model_channels=32, out_channels=4, num_res_blocks=1,
                 attention_resolutions=[0], dropout=0.1, channel_mult=[1, 2, 4, 8], num_heads=1, num_head_channels=64)}


def _int_expr(expr, env):
    """Evalúa una expresión de bash como $((num_classes * 2)): solo enteros, variables conocidas y + - * / ( )."""
    e = re.sub(r"[A-Za-z_]\w*", lambda m: str(env[m.group(0)]), expr)
    if not re.fullmatch(r"[\d\s+\-*/()]+", e):
        raise ValueError(f"expresión no soportada: {expr!r}")
    return int(eval(e, {"__builtins__": {}}, {}))  # noqa: S307 — ya se validó que solo hay números y operadores


def _sh_args(path):
    """Opciones del bloque ARGS=( ... ) de un script de Flow-SSN -> {opción: [valores]}, con $variables sustituidas."""
    txt = open(path).read()
    env = {k: int(v) for k, v in re.findall(r"^\s*(\w+)=(\d+)\s*$", txt, re.M)}
    i = txt.index("ARGS=(")
    body = txt[i + len("ARGS=("): txt.index("\n)", i)]
    out = {}
    for line in body.splitlines():
        line = line.split("#", 1)[0].strip()
        if not line.startswith("--"):
            continue
        line = re.sub(r"\$\(\((.*?)\)\)", lambda m: str(_int_expr(m.group(1), env)), line)
        line = re.sub(r"\$(\w+)", lambda m: str(env[m.group(1)]) if m.group(1) in env else m.group(0), line)
        toks = line.split()
        key, _, val = toks[0][2:].partition("=")
        out[key] = ([val] if val else []) + toks[1:]
    return out


def _flowssn_unet_cfg(a, prefix=""):
    def g(k):
        return a[prefix + k]
    return dict(input_shape=tuple(int(v) for v in g("input_shape")), model_channels=int(g("model_channels")[0]),
                out_channels=int(g("out_channels")[0]), num_res_blocks=int(g("num_res_blocks")[0]),
                attention_resolutions=[int(v) for v in g("attention_resolutions")], dropout=float(g("dropout")[0]),
                channel_mult=[int(v) for v in g("channel_mult")], num_heads=int(g("num_heads")[0]),
                num_head_channels=int(g("num_head_channels")[0]))


def _get_flowssn_repo(dest, log=print):
    """Clona el repo oficial de Flow-SSN en dest y fija el commit revisado. Devuelve el commit usado."""
    if not os.path.isdir(os.path.join(dest, "flowssn")):
        shutil.rmtree(dest, ignore_errors=True)
        try:
            subprocess.run(["git", "clone", "--quiet", "--depth", "1", FLOWSSN_REPO, dest], check=True, timeout=300,
                           capture_output=True)
        except Exception:  # noqa: BLE001 — sin git: el zip de ese commit
            import zipfile
            import urllib.request
            os.makedirs(dest, exist_ok=True)
            zp = os.path.join(dest, "repo.zip")
            urllib.request.urlretrieve(f"{FLOWSSN_REPO}/archive/{FLOWSSN_COMMIT}.zip", zp)
            with zipfile.ZipFile(zp) as z:
                z.extractall(dest)
            inner = os.path.join(dest, f"flow-ssn-{FLOWSSN_COMMIT}")
            for n in os.listdir(inner):
                shutil.move(os.path.join(inner, n), os.path.join(dest, n))
            return FLOWSSN_COMMIT
    try:
        head = subprocess.run(["git", "-C", dest, "rev-parse", "HEAD"], capture_output=True, text=True,
                              timeout=30).stdout.strip()
    except Exception:  # noqa: BLE001
        return "?"
    if head and head != FLOWSSN_COMMIT:
        try:
            subprocess.run(["git", "-C", dest, "fetch", "--quiet", "--depth", "1", "origin", FLOWSSN_COMMIT],
                           check=True, timeout=180, capture_output=True)
            subprocess.run(["git", "-C", dest, "checkout", "--quiet", FLOWSSN_COMMIT], check=True, timeout=60,
                           capture_output=True)
            head = FLOWSSN_COMMIT
        except Exception:  # noqa: BLE001
            log(f"ℹ️ No pude fijar el commit revisado ({FLOWSSN_COMMIT[:7]}); se mide el actual ({head[:7]}).")
    return head


def _import_flowssn_unet(repo):
    import importlib
    for k in [k for k in sys.modules if k == "flowssn" or k.startswith("flowssn.")]:
        del sys.modules[k]
    sys.path.insert(0, repo)
    try:
        return importlib.import_module("flowssn.nn.unet")
    finally:
        sys.path.remove(repo)


def _torch_flops(fn):
    """FLOPs según el contador de PyTorch (cuenta 2 por cada multiplicación-suma de convoluciones y matmuls)."""
    from torch.utils.flop_counter import FlopCounterMode
    with FlopCounterMode(display=False) as fc, torch.no_grad():
        fn()
    return float(fc.get_total_flops())


def _lidc_split_of(repo):
    """Cómo parte LIDC su script de preprocesamiento (datasets/lidc.py)."""
    p = os.path.join(repo, "datasets", "lidc.py")
    if not os.path.exists(p):
        return None
    src = open(p).read()
    calls = re.findall(r"train_test_split\((.*?)\)", src, re.S)
    sizes = [float(v) for c in calls for v in re.findall(r"test_size\s*=\s*([\d.]+)", c)]
    seeded = any("random_state" in c for c in calls) or bool(re.search(r"\b(np\.)?random\.seed\(", src))
    out = dict(test_sizes=sizes, seeded=seeded, by_series="series_uid" in src)
    if len(sizes) == 2:
        te = sizes[0]
        va = (1 - te) * sizes[1]
        out.update(train=1 - te - va, val=va, test=te)
    return out


def check_flowssn_official(root=None, workdir=None, log=print):
    """Mide el costo del Flow-SSN OFICIAL (su código y su configuración de LIDC) con el contador de PyTorch, lo
    compara con la tabla 6 de su artículo y con nuestras corridas, y revisa cómo parte LIDC su código. Escribe
    <root>/analisis/costo_flowssn.md (y .json). No entrena nada; tarda segundos en CPU. Si algo falla (p. ej. sin
    internet), lo dice y no detiene el notebook."""
    outdir = os.path.join(root, "analisis") if root else None
    workdir = workdir or ("/content/flow-ssn-oficial" if os.path.isdir("/content") else
                          os.path.join(tempfile.gettempdir(), "flow-ssn-oficial"))
    res = dict(ok=False, repo=FLOWSSN_REPO)
    try:
        commit = _get_flowssn_repo(workdir, log)
        res["commit"] = commit
        U = _import_flowssn_unet(workdir)
        cfg_src = "scripts/run_continuous_lidc.sh"
        try:
            a = _sh_args(os.path.join(workdir, "scripts", "run_continuous_lidc.sh"))
            cfgs = {"flow": _flowssn_unet_cfg(a), "base": _flowssn_unet_cfg(a, "base_")}
        except Exception as e:  # noqa: BLE001
            cfgs, cfg_src = FLOWSSN_LIDC_FALLBACK, f"configuración fija (no pude leer el script: {e!r})"
        res["config"], res["config_source"] = cfgs, cfg_src
        torch.manual_seed(0)
        base, flow = U.UNetModel(**cfgs["base"]).eval(), U.UNetModel(**cfgs["flow"]).eval()
        fb = _torch_flops(lambda: base(torch.zeros(1, *cfgs["base"]["input_shape"])))
        ff = _torch_flops(lambda: flow(torch.zeros(1, *cfgs["flow"]["input_shape"]), torch.full((1,), 0.5)))
        res.update(params_base=int(sum(p.numel() for p in base.parameters())),
                   params_flow=int(sum(p.numel() for p in flow.parameters())),
                   macs_base=fb / 2, macs_step=ff / 2, flops_base=fb, flops_step=ff)
        rows6 = []
        for T, pub in sorted(FLOWSSN_TABLE6.items()):
            macs, flops = (fb + T * ff) / 2, fb + T * ff
            rows6.append(dict(T=T, macs=macs, flops=flops, published=pub, ratio_macs=pub / macs, ratio_flops=pub / flops))
        res["table6"] = rows6
        if all(abs(r["ratio_macs"] - 1) < 0.05 for r in rows6):
            res["verdict"] = "macs"
        elif all(abs(r["ratio_flops"] - 1) < 0.05 for r in rows6):
            res["verdict"] = "flops"
        else:
            res["verdict"] = "ninguno"
        # nuestro contador = el de PyTorch (sobre nuestra reimplementación, en este mismo entorno)
        try:
            cfg = dict(DEFAULTS)
            cfg.update(model="flowssn")
            m = build_model(cfg, 1).to("cpu").eval()
            img = torch.zeros(1, 1, 128, 128)
            gen = torch.Generator().manual_seed(0)
            mods = list(m.modules())
            T0 = int(cfg["flow_T"])
            with torch.no_grad():
                h1 = _count_macs(lambda: sample_masks(m, cfg, img, 1, gen, T0, None), mods)
                h2 = _count_macs(lambda: sample_masks(m, cfg, img, 2, gen, T0, None), mods)
            t1 = _torch_flops(lambda: sample_masks(m, cfg, img, 1, gen, T0, None)) / 2
            t2 = _torch_flops(lambda: sample_masks(m, cfg, img, 2, gen, T0, None)) / 2
            res["ours_check"] = dict(T=T0, hook_first=h1, hook_extra=h2 - h1, torch_first=t1, torch_extra=t2 - t1)
        except Exception as e:  # noqa: BLE001
            res["ours_check"] = dict(error=repr(e))
        # nuestras corridas de LIDC (lo que reportan las tablas)
        try:
            rows = ([r for r in collect(root) if r["dataset"] in ("lidc", "lidc_hpu")]
                    if root and os.path.isdir(os.path.join(root, "runs")) else [])
            if rows:
                ds0 = "lidc" if any(r["dataset"] == "lidc" for r in rows) else "lidc_hpu"
                rows = [r for r in rows if r["dataset"] == ds0]
                agg = aggregate(rows)
                fsn, best = agg.get((ds0, "flowssn")), best_k_refs(rows).get(ds0, REF)
                cam = agg.get((ds0, best))
                if fsn and _num(fsn.get("macs_extra")) and fsn.get("T"):
                    res["ours_runs"] = dict(dataset=ds0, T=int(fsn["T"]), macs_first=fsn["macs_first"],
                                            macs_extra=fsn["macs_extra"], step=fsn["macs_extra"] / int(fsn["T"]),
                                            gmacs100_flowssn=fsn.get("gmacs100"), cam_config=best,
                                            gmacs100_cam=(cam or {}).get("gmacs100"))
        except Exception as e:  # noqa: BLE001 — la medición oficial vale aunque no se puedan leer las corridas
            res["ours_runs_error"] = repr(e)
        try:
            res["lidc_split"] = _lidc_split_of(workdir)
        except Exception as e:  # noqa: BLE001
            res["lidc_split"] = None
            res["lidc_split_error"] = repr(e)
        res["ok"] = True
    except Exception as e:  # noqa: BLE001
        res["error"] = repr(e)
    md = _flowssn_cost_md(res)
    if outdir:
        os.makedirs(outdir, exist_ok=True)
        with open(os.path.join(outdir, "costo_flowssn.md"), "w") as f:
            f.write(md)
        with open(os.path.join(outdir, "costo_flowssn.json"), "w") as f:
            json.dump(res, f, indent=1, default=str)
    if res["ok"]:
        log(f"Flow-SSN oficial ({res.get('commit', '?')[:7]}): prior {res['macs_base'] / 1e9:.2f} GMACs + "
            f"{res['macs_step'] / 1e9:.3f} GMACs por paso → T=50: {res['table6'][0]['macs'] / 1e9:.1f} GMACs "
            f"(su tabla 6: {FLOWSSN_TABLE6[50] / 1e9:.0f} G). Su tabla reporta "
            + {"macs": "MACs.", "flops": "FLOPs.", "ninguno": "algo que no coincide ni con MACs ni con FLOPs."}[res["verdict"]]
            + (f" Detalle: {os.path.join(outdir, 'costo_flowssn.md')}" if outdir else ""))
    else:
        log(f"⚠️ No pude medir el Flow-SSN oficial: {res.get('error')}. El resto del análisis no depende de esto.")
    return res


def _flowssn_cost_md(r):
    g = lambda v: f"{v / 1e9:.2f}"  # noqa: E731
    L = ["# Costo de Flow-SSN: su código oficial contra su tabla 6", ""]
    if not r.get("ok"):
        return "\n".join(L + [f"No se pudo medir: `{r.get('error')}`.", "",
                              "Hace falta internet para clonar " + FLOWSSN_REPO + ". El resto del análisis no depende "
                              "de esto.", ""])
    c = r["config"]
    L += [f"- **Código:** {FLOWSSN_REPO}, commit `{r.get('commit', '?')[:7]}`; configuración de LIDC de "
          f"`{r['config_source']}`.",
          f"  - Prior: U-Net de {c['base']['model_channels']} canales, multiplicadores {c['base']['channel_mult']}, "
          f"entrada {tuple(c['base']['input_shape'])}. Se corre **una vez por imagen**.",
          f"  - Flujo: U-Net de {c['flow']['model_channels']} canales, multiplicadores {c['flow']['channel_mult']}, "
          f"entrada {tuple(c['flow']['input_shape'])}. Se corre **una vez por paso y por muestra** (Euler).",
          "- **Contador:** `torch.utils.flop_counter` de PyTorch, que cuenta 2 FLOPs por multiplicación-suma; "
          "aquí MACs = FLOPs / 2, la misma unidad de nuestras tablas.", "",
          "| Parte | Parámetros | GMACs | GFLOPs |", "|---|---|---|---|",
          f"| Prior | {r['params_base'] / 1e6:.2f}M (su tabla 4: 14.4M) | {g(r['macs_base'])} | {g(r['flops_base'])} |",
          f"| Flujo, por paso | {r['params_flow'] / 1e3:.0f}K (su tabla 4: 150K) | {r['macs_step'] / 1e9:.3f} | "
          f"{r['flops_step'] / 1e9:.3f} |", "",
          "| Pasos | Prior + T × flujo, GMACs | En GFLOPs | Su tabla 6 (\"FLOPS\") | Tabla 6 / GMACs |",
          "|---|---|---|---|---|"]
    for t in r["table6"]:
        L.append(f"| T={t['T']} | {t['macs'] / 1e9:.1f} | {t['flops'] / 1e9:.1f} | {t['published'] / 1e9:.0f} G | "
                 f"{t['ratio_macs']:.3f} |")
    v = r["verdict"]
    L += ["", "**Conclusión:** " + {
        "macs": "los números de su tabla 6 coinciden con **MACs** (diferencia < 5%), no con FLOPs (que serían el "
                "doble). Se comparan directamente con los GMACs de nuestras tablas.",
        "flops": "los números de su tabla 6 coinciden con **FLOPs**: para compararlos con nuestras tablas (MACs) hay "
                 "que dividirlos entre 2.",
        "ninguno": "los números de su tabla 6 no coinciden ni con MACs ni con FLOPs de su código: no los uses para "
                   "comparar costos; usa nuestra medición."}[v], ""]
    oc = r.get("ours_check") or {}
    if "error" not in oc and oc:
        same = abs(oc["hook_extra"] - oc["torch_extra"]) <= 1e-3 * max(1.0, oc["torch_extra"])
        L += [f"**Nuestro contador** (el de las tablas) contra el de PyTorch, sobre nuestra reimplementación de "
              f"Flow-SSN con T={oc['T']}: 1.ª muestra {g(oc['hook_first'])} vs {g(oc['torch_first'])} GMACs; cada "
              f"muestra extra {g(oc['hook_extra'])} vs {g(oc['torch_extra'])} GMACs → "
              + ("✅ cuentan lo mismo." if same else "⚠️ no coinciden: revisar antes de comparar."), ""]
        L += [f"**Flujo por paso:** el oficial {r['macs_step'] / 1e9:.3f} GMACs; el nuestro "
              f"{oc['torch_extra'] / oc['T'] / 1e9:.3f} GMACs"
              + (" (misma arquitectura)." if abs(oc['torch_extra'] / oc['T'] / r['macs_step'] - 1) < 0.02 else "."), ""]
    o = r.get("ours_runs")
    if o:
        T = o["T"]
        off100 = r["macs_base"] + 100 * T * r["macs_step"]
        L += [f"**Con 100 muestras ({DS_NAMES.get(o['dataset'], o['dataset'])}, T={T}):** la configuración oficial "
              f"costaría {off100 / 1e9:,.0f} GMACs (su prior es más grande que nuestro tronco)"
              + (f"; nuestra reimplementación, {o['gmacs100_flowssn']:,.0f}" if _num(o.get("gmacs100_flowssn")) else "")
              + (f"; el caminito ({label(o['cam_config'])}), {o['gmacs100_cam']:,.0f}." if _num(o.get("gmacs100_cam"))
                 else ".")]
        if _num(o.get("gmacs100_cam")) and _num(o.get("gmacs100_flowssn")):
            L += [f"La ventaja del caminito es de {o['gmacs100_flowssn'] / o['gmacs100_cam']:.1f}× contra nuestra "
                  f"reimplementación y de {off100 / 1e9 / o['gmacs100_cam']:.1f}× contra la configuración oficial.", ""]
        else:
            L.append("")
    sp = r.get("lidc_split")
    if sp:
        if "test" in sp:
            parts = f"{sp['train'] * 100:.0f}/{sp['val'] * 100:.0f}/{sp['test'] * 100:.0f}"
            L += [f"**Split de LIDC en su código** (`datasets/lidc.py`): `train_test_split` con test_size={sp['test_sizes'][0]} "
                  f"y luego {sp['test_sizes'][1]} sobre el resto → {parts} (entrenamiento/validación/prueba)"
                  + (" por serie" if sp.get("by_series") else "")
                  + (", con semilla fija." if sp.get("seeded") else ", **sin semilla fija** (cada corrida del script "
                     "da otra partición).")
                  + " Su artículo dice 60/20/20. El nuestro es el mismo esquema por serie con semilla fija.", ""]
        else:
            L += [f"**Split de LIDC en su código:** no pude leer las proporciones ({sp}).", ""]
    if v == "macs":
        t50 = r["table6"][0]
        same_step = ("error" not in oc and oc and abs(oc["torch_extra"] / oc["T"] / r["macs_step"] - 1) < 0.02)
        L += ["**Texto para Methods (inglés):**", "",
              f"> All costs are reported as multiply–accumulate operations (MACs) per image. Using the official "
              f"Flow-SSN code (commit {r.get('commit', '?')[:7]}) with its LIDC-IDRI configuration, the prior costs "
              f"{r['macs_base'] / 1e9:.1f} GMACs and each flow step {r['macs_step'] / 1e9:.2f} GMACs, i.e. "
              f"{t50['macs'] / 1e9:.1f} GMACs per sample for T = {t50['T']}, which matches the "
              f"{t50['published'] / 1e9:.0f} G reported in Table 6 of the Flow-SSN paper; that table therefore reports "
              "MACs." + (" Our re-implementation has the same per-step flow cost." if same_step else ""), ""]
    return "\n".join(L)


# ============================================================================ línea de comandos
if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Corre la suite (reanudable) y analiza los resultados.")
    ap.add_argument("--root", default="flowseg_paper")
    ap.add_argument("--datasets", default="lidc,refuge,ima")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--preset", default="paper", choices=PRESET_NAMES)
    ap.add_argument("--no_ablations", action="store_true")
    ap.add_argument("--workers", default="auto", help="experimentos a la vez en la GPU: auto o un número máximo")
    a = ap.parse_args()
    print(env_info())
    dss = a.datasets.split(",")
    paths, _ = prepare_all(dss, os.path.join(a.root, "data"), raw_dir=os.path.join(a.root, "raw"))
    if "lidc" not in paths and "lidc_hpu" in paths:
        dss = ["lidc_hpu" if d == "lidc" else d for d in dss]
    q = default_queue(dss, tuple(int(s) for s in a.seeds.split(",")), ablations=not a.no_ablations,
                      ablation_datasets=("lidc", "lidc_hpu"))
    run_parallel(q, os.path.join(a.root, a.preset), paths, a.preset, workers=a.workers)
    analyze(os.path.join(a.root, a.preset))
