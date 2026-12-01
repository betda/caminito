"""Pruebas unitarias de lo nuevo en flowseg v2.5 (CPU, sin internet)."""
import csv
import os
import pickle
import shutil
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # flowseg.py is in the repository root
import flowseg as fs  # noqa: E402

TMP = tempfile.mkdtemp(prefix="v25_unit_")
OK = []


def ok(name):
    OK.append(name)
    print("ok", name, flush=True)


def _mk_rows(name, arrs, key="ged100"):
    rows = []
    for s, a in enumerate(arrs):
        d = os.path.join(TMP, "gd", f"{name}_s{s}")
        os.makedirs(d, exist_ok=True)
        np.savez(os.path.join(d, "perimage.npz"), **{key: a})
        rows.append(dict(path=d, tag="", seed=s, keymap={}))
    return rows


def test_grouped_diff():
    rng = np.random.default_rng(0)
    n = 400
    base = np.repeat(rng.normal(0, 1, n // 4), 4)  # 4 imágenes idénticas por grupo: correlación perfecta
    A = _mk_rows("a", [base * 0.1 - 0.01 + rng.normal(0, 0.001, n) for _ in range(3)])
    B = _mk_rows("b", [np.zeros(n) for _ in range(3)])
    lab_img = np.arange(n).astype(str)
    lab_grp = np.array([f"g{i // 4}" for i in range(n)])
    t1 = fs._grouped_diff(A, B, "ged100", lab_img)
    t2 = fs._grouped_diff(A, B, "ged100", lab_grp)
    t0 = fs._pair_diff(A, B, "ged100")
    assert abs(t1["diff"] - t2["diff"]) < 1e-12 and abs(t0["diff"] - t1["diff"]) < 1e-12
    w0, w1, w2 = t0["hi"] - t0["lo"], t1["hi"] - t1["lo"], t2["hi"] - t2["lo"]
    assert abs(w1 - w0) / w0 < 0.15, (w0, w1)  # grupos de 1 = bootstrap por imagen
    assert 1.6 < w2 / w1 < 2.5, (w1, w2)       # grupos de 4 idénticos: ≈ √4 más ancho
    assert t2["n_groups"] == n // 4 and t1["n_groups"] == n
    assert t2["lo_h"] <= t2["hi_h"]
    # la variación entre semillas ensancha el IC jerárquico
    A2 = _mk_rows("a2", [base * 0.1 - 0.01 + off for off in (-0.02, 0.0, 0.02)])
    t3 = fs._grouped_diff(A2, B, "ged100", lab_grp)
    # SD del promedio de 3 semillas remuestreadas ≈ SD del bootstrap de grupos aquí: el IC jerárquico ≈ √2 más ancho
    assert 1.25 < (t3["hi_h"] - t3["lo_h"]) / (t3["hi"] - t3["lo"]) < 1.7, t3
    # max_test: etiquetas más largas que las imágenes evaluadas
    t4 = fs._grouped_diff(A, B, "ged100", np.concatenate([lab_grp, lab_grp]))
    assert t4 and abs(t4["diff"] - t2["diff"]) < 1e-12
    # NaN en una semilla: se descarta esa imagen
    A5 = _mk_rows("a5", [np.where(np.arange(n) == 3, np.nan, base) for _ in range(3)])
    t5 = fs._grouped_diff(A5, B, "ged100", lab_grp)
    assert t5["n_images"] == n - 1
    ok("grouped_diff")


def test_qual_pick():
    N, H = 60, 16
    A = np.zeros((N, 4, H, H), bool)
    nr = np.full(N, 4)
    for i in range(N):
        for a in range(4):
            r = 2 + (i % 5) + a * (i % 3)
            A[i, a, max(0, 8 - r):8 + r, max(0, 8 - r):8 + r] = True
    A[0] = False  # imagen vacía: no se elige
    idx, dis = fs.qual_pick(A, nr, 4, min_px=4)
    assert 3 <= len(idx) <= 4 and 0 not in idx and dis == sorted(dis), (idx, dis)
    ok("qual_pick")


def test_best_T():
    rows = []
    for ds in ("lidc", "refuge"):
        for s in range(3):
            vT = {"1": 0.5, "2": 0.3, "4": 0.25, "8": 0.24, "16": 0.241 if ds == "lidc" else 0.23}
            for T in (1, 2, 4, 8, 16):
                rows.append(dict(dataset=ds, method="fm", config="fm" if T == 8 else f"fm_T{T}", seed=s, T=T,
                                 val_ged_T=vT))
            vF = {"10": 0.2, "50": 0.21} if ds == "lidc" else {"10": 0.2, "50": 0.2}
            for T in (10, 50):
                rows.append(dict(dataset=ds, method="flowssn", config="flowssn" if T == 50 else "flowssn_T10",
                                 seed=s, T=T, val_ged_T=vF))
    sel, tab = fs.best_T_refs(rows)
    assert sel[("lidc", "fm")] == "fm" and sel[("refuge", "fm")] == "fm_T16", sel
    assert sel[("lidc", "flowssn")] == "flowssn_T10"
    assert sel[("refuge", "flowssn")] == "flowssn_T10"  # empate: el T menor
    assert tab[("lidc", "fm")]["T"] == 8 and tab[("lidc", "fm")]["stats"][8][2] == 3
    # una semilla sin val_T de algún T: ese T no compite
    rows2 = [dict(r) for r in rows]
    for r in rows2:
        if r["dataset"] == "refuge" and r["method"] == "fm" and r["seed"] == 2:
            r["val_ged_T"] = {k: v for k, v in r["val_ged_T"].items() if k != "16"}
    sel2, _ = fs.best_T_refs(rows2)
    assert sel2[("refuge", "fm")] == "fm", sel2
    ok("best_T_refs")


def _t(m, ds, cls, k=2):
    lo, hi = {"nuestro_mejor": (-0.02, -0.006), "equivalentes": (-0.003, 0.003), "control_mejor": (0.006, 0.02),
              "no_concluyente": (-0.01, 0.01)}[cls]
    return dict(control=m, k=k, k_ref=k, ref=fs._cfg_k("cam_dec", k), config=fs._cfg_k(m, k), kind="mismos pasos",
                diff=(lo + hi) / 2, lo=lo, hi=hi, p=0.001, p_holm=0.01, clase=cls, n_seeds=3, dataset=ds)


def _mech(core_cls, ext):
    mech = {}
    for ds in ("lidc", "refuge"):
        dec = {m: _t(m, ds, core_cls.get(m, "nuestro_mejor")) for m in fs.MECH_METHODS}
        mech[ds] = dict(kstar=2, ref="cam_dec_k2", tests=list(dec.values()), decision=dec,
                        present=list(fs.MECH_METHODS), head_params={})
    for ds, cls in ext.items():
        dec = {"cam_d0_shared": _t("cam_d0_shared", ds, cls)}
        mech[ds] = dict(kstar=2, ref="cam_dec_k2", tests=list(dec.values()), decision=dec, present=["cam_d0_shared"],
                        head_params={})
    return mech


def test_mech_summary():
    txt = "\n".join(fs.mechanism_summary(_mech({}, {"lidc_hpu": "equivalentes", "ima": "nuestro_mejor"}), {}))
    assert "✅ **Mecanismo:**" in txt, txt
    assert "Extensión" in txt and "no pierde" in txt and "confunde" in txt
    assert "LIDC" in txt.split("Qué se puede afirmar")[1].split("\n")[0]
    txt = "\n".join(fs.mechanism_summary(_mech({}, {"lidc_hpu": "nuestro_mejor", "ima": "nuestro_mejor"}), {}))
    assert "también es mejor que una cabeza compartida" in txt, txt
    txt = "\n".join(fs.mechanism_summary(_mech({}, {"ima": "control_mejor"}), {}))
    assert "❌ en algún dataset gana" in txt and "✅ **Mecanismo:**" in txt
    txt = "\n".join(fs.mechanism_summary(_mech({"cam_d0x4": "equivalentes"}, {}), {}))
    assert "Costo, no calidad" in txt and "Extensión" not in txt
    # solo el control DDP en todos lados (sin núcleo de 3 controles): la regla sobre los datasets que haya
    m = {ds: v for ds, v in _mech({}, {"ima": "nuestro_mejor"}).items() if ds == "ima"}
    txt = "\n".join(fs.mechanism_summary(m, {}))
    assert "Qué se puede afirmar" in txt
    ok("mechanism_summary")


def test_csv_patient():
    p = os.path.join(TMP, "img_metadata.csv")
    with open(p, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["isic_id", "patient_id", "lesion_id", "x"])
        w.writerow(["ISIC_0000001", "IP_1", "IL_1", "a"])
        w.writerow(["ISIC_0000002", "", "IL_2", "b"])
    d = fs._csv_patient_lesion(p)
    assert d["ISIC_0000001"] == ("IP_1", "IL_1") and d["ISIC_0000002"] == ("", "IL_2"), d
    assert fs._find_key({"a": [{"metadata": {"clinical": {"patient_id": "IP_9"}}}]}, ("patient_id",)) == "IP_9"
    ok("csv_patient_lesion")


def test_groups_lidc():
    dd, raw = os.path.join(TMP, "lidcdata"), os.path.join(TMP, "raw")
    os.makedirs(os.path.join(dd, "raw"), exist_ok=True)
    rng = np.random.default_rng(0)
    data = {}
    for s in range(30):
        pid = f"LIDC-IDRI-{s // 2:04d}"  # 2 series por paciente
        for z in range(int(rng.integers(2, 6))):
            data[f"{pid}_s{s}_z{z}"] = dict(image=rng.random((130, 126)).astype(np.float32),
                                            masks=[(rng.random((130, 126)) > 0.9).astype(np.uint8) for _ in range(4)],
                                            series_uid=f"1.2.3.{s}")
    with open(os.path.join(dd, "raw", "data_lidc.pickle"), "wb") as f:
        pickle.dump(data, f)
    fs.prepare_lidc(dd, raw_dir=raw, size=128)
    fs.prepare_groups(["lidc"], dd, raw_dir=raw)
    g = fs.load_groups(dd, "lidc")
    with np.load(os.path.join(dd, "lidc.npz")) as z:
        n_te = z["x_te"].shape[0]
    assert g and g["level"] == "paciente" and len(g["labels"]) == n_te, g
    assert set(g["meta"]["levels"]) == {"serie", "paciente"} and g["meta"]["levels"]["serie"] == 6
    # con otra semilla de partición el .npz no coincide: no se guardan grupos
    os.remove(fs.groups_path(dd, "lidc"))
    with np.load(os.path.join(dd, "lidc.npz")) as z:
        arrs = {k: z[k] for k in z.files}
    arrs["x_te"] = arrs["x_te"].copy()
    arrs["x_te"][0] += 1
    np.savez(os.path.join(dd, "lidc.npz"), **arrs)
    fs.prepare_groups(["lidc"], dd, raw_dir=raw)
    assert fs.load_groups(dd, "lidc") is None
    ok("groups_lidc")


def _png(path, a):
    from PIL import Image
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)).save(path)


def test_groups_hpu():
    dd, raw = os.path.join(TMP, "hpudata"), os.path.join(TMP, "raw")
    ex = os.path.join(raw, "lidc_hpu", "x")
    rng = np.random.default_rng(1)
    for p in range(5):
        pid = f"LIDC-IDRI-{p + 10:04d}"
        for z in range(3):
            stem = f"z-{100 + z}.5_c{z % 2}"
            _png(os.path.join(ex, "test", "images", pid, stem + ".png"), rng.random((128, 128)))
            for l in range(4):
                _png(os.path.join(ex, "test", "gt", pid, f"{stem}_l{l}.png"), rng.random((128, 128)) > 0.8)
    open(os.path.join(ex, ".test_ok"), "w").close()
    X, A = fs._lidc_hpu_split(ex, "test", 128)
    X2, A2, paths = fs._lidc_hpu_split(ex, "test", 128, return_paths=True)
    assert np.array_equal(X, X2) and len(paths) == len(X) == 15
    os.makedirs(dd, exist_ok=True)
    tr = (X[:4], A[:4], np.full(4, 4, np.uint8), None)
    fs._save_dataset(os.path.join(dd, "lidc_hpu.npz"), dict(name="lidc_hpu", C=1, H=128, W=128, Amax=4),
                     {"tr": tr, "va": tr, "te": (X, A, np.full(len(X), 4, np.uint8), None)})
    fs.prepare_groups(["lidc_hpu"], dd, raw_dir=raw)
    g = fs.load_groups(dd, "lidc_hpu")
    assert g and g["level"] == "paciente" and g["n"] == 5 and len(g["labels"]) == 15, g
    assert all(lab.startswith("LIDC-IDRI-") for lab in g["labels"])
    ok("groups_lidc_hpu")


def test_groups_ima():
    dd, raw = os.path.join(TMP, "imadata"), os.path.join(TMP, "raw")
    fake = os.path.join(TMP, "zenodo")
    os.makedirs(fake, exist_ok=True)
    ids = [f"ISIC_{i:07d}" for i in range(1, 13)]
    anns = {i: 2 + (k % 3) for k, i in enumerate(ids)}
    with open(os.path.join(fake, "seg_metadata_multiannotator_subset.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ISIC_id", "seg_filename", "annotator"])
        for i in ids:
            for a in range(anns[i]):
                w.writerow([i, f"{i}_seg_A{a}.png", f"A{a}"])
            w.writerow([i, f"{i}_seg_ST_x.png", "ST"])
    shutil.copy(os.path.join(fake, "seg_metadata_multiannotator_subset.csv"), os.path.join(fake, "seg_metadata.csv"))
    test_ids = ids[4:]
    for fn, sub in (("test.csv", test_ids), ("train.csv", ids[:3]), ("val.csv", ids[3:4])):
        with open(os.path.join(fake, fn), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["isic_id"])
            for i in sub:
                w.writerow([i])
    with open(os.path.join(fake, "img_metadata.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["isic_id", "patient_id", "lesion_id"])
        for k, i in enumerate(ids):
            w.writerow([i, f"IP_{k // 3}" if k != 7 else "", f"IL_{k // 2}"])
    fs.IMA_URL = os.path.join(fake, "{f}")
    called = []
    fs._isic_patient_lesion = lambda i, tries=3: (called.append(i), ("", ""))[1]
    n_te = np.array([anns[i] for i in test_ids], np.uint8)
    os.makedirs(dd, exist_ok=True)
    X = np.zeros((len(test_ids), 3, 8, 8), np.uint8)
    Am = np.zeros((len(test_ids), 5, 8, 8), bool)
    sp = (X, Am, n_te, None)
    fs._save_dataset(os.path.join(dd, "ima.npz"), dict(name="ima", C=3, H=8, W=8, Amax=5), {"tr": sp, "va": sp, "te": sp})
    fs.prepare_groups(["ima"], dd, raw_dir=raw)
    g = fs.load_groups(dd, "ima")
    assert g and g["level"] == "paciente" and len(g["labels"]) == len(test_ids), g
    assert called == ["ISIC_0000008"], called  # la única sin paciente se busca en el ISIC Archive
    assert g["meta"]["sin_paciente"] == 1 and "les:IL_3" in set(g["labels"])
    # entrenamiento+validación = imágenes 1-4 (pacientes IP_0 e IP_1; lesiones IL_0 e IL_1); prueba = 5-12:
    # comparten paciente las de IP_1 (5 y 6) y lesión las de IL_1... ninguna (IL_2 en adelante)
    fg = g["meta"]["fuga"]
    assert fg["paciente"] == 2 and fg["lesion"] == 0 and fg["n_test"] == 8, fg
    # partición aleatoria (cuando no se encontraron los CSV oficiales al preparar los datos)
    dd2 = os.path.join(TMP, "imadata2")
    os.makedirs(dd2, exist_ok=True)
    perm = np.random.RandomState(0).permutation(len(ids))
    te = [ids[i] for r_, i in enumerate(perm) if r_ >= 0.8 * len(ids)]
    sp2 = (X[:len(te)], Am[:len(te)], np.array([anns[i] for i in te], np.uint8), None)
    fs._save_dataset(os.path.join(dd2, "ima.npz"), dict(name="ima", C=3, H=8, W=8, Amax=5,
                                                       split_note="split aleatorio 70/10/20 (no encontré los CSV)"),
                     {"tr": sp2, "va": sp2, "te": sp2})
    fs.prepare_groups(["ima"], dd2, raw_dir=raw)
    g2 = fs.load_groups(dd2, "ima")
    assert g2 and len(g2["labels"]) == len(te) and "aleatoria" in g2["meta"]["particion"], g2
    ok("groups_ima")


def test_queue():
    q = fs.missing_queue((0, 1, 2), ddp=True, val_T=True)
    assert q[0] in [("lidc", "fm", 0), ("lidc", "flowssn", 0)] and q[0][1] in ("fm", "flowssn")
    assert ("lidc_hpu", "cam_d0_shared", 2) in q and ("ima", "cam_d0_shared", 0) in q
    assert ("ima", "flowssn", 2) in q and len(q) == len(set(q))
    q0 = fs.missing_queue((0, 1, 2))
    assert not any(m == "cam_d0_shared" and ds in ("lidc_hpu", "ima") for ds, m, _ in q0)
    assert fs.val_T_cands(fs.make_cfg("fm", "lidc")) == (1, 2, 4, 8, 16)
    assert fs.val_T_cands(fs.make_cfg("flowssn", "lidc")) == (10, 50)
    assert fs.val_T_cands(fs.make_cfg("cam_dec", "lidc")) == ()
    ok("missing_queue / val_T_cands")


if __name__ == "__main__":
    for fn in (test_grouped_diff, test_qual_pick, test_best_T, test_mech_summary, test_csv_patient, test_groups_lidc,
               test_groups_hpu, test_groups_ima, test_queue):
        fn()
    print(f"\nTODAS OK ({len(OK)}): {', '.join(OK)}")
    shutil.rmtree(TMP, ignore_errors=True)
