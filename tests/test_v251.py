"""Pruebas de lo nuevo en flowseg v2.5.1 (sensibilidad de IMA++ al traslape de pacientes). CPU, sin internet.

1) ima_leak_flags con CSV de IMA++ simulados: banderas imagen por imagen, caché y detección de un orden distinto.
2) ima_sensitivity sobre corridas reales del e2e de la v2.5 (carpeta E2E_ROOT): el subconjunto «todas» reproduce
   exactamente las pruebas sin máscara, los subconjuntos usan solo sus imágenes y la máscara no queda puesta.
"""
import csv
import glob
import json
import os
import shutil
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # flowseg.py is in the repository root
import flowseg as fs  # noqa: E402

TMP = tempfile.mkdtemp(prefix="v251_")
E2E = os.environ.get("E2E_DIR", "")  # folder printed by test_v25_e2e.py (TMP=...); without it two tests are skipped
OK = []


def ok(name):
    OK.append(name)
    print("ok", name, flush=True)


def fake_zenodo(folder, test_ids, train_ids, val_ids, anns, patient, lesion):
    """CSV con la misma estructura que los de IMA++ en Zenodo."""
    os.makedirs(folder, exist_ok=True)
    ids = train_ids + val_ids + test_ids
    with open(os.path.join(folder, "seg_metadata_multiannotator_subset.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ISIC_id", "seg_filename", "annotator"])
        for i in ids:
            for a in range(anns[i]):
                w.writerow([i, f"{i}_seg_A{a}.png", f"A{a}"])
            w.writerow([i, f"{i}_seg_ST_x.png", "ST"])
            w.writerow([i, f"{i}_seg_MV_x.png", "MV"])
    shutil.copy(os.path.join(folder, "seg_metadata_multiannotator_subset.csv"), os.path.join(folder, "seg_metadata.csv"))
    for fn, sub in (("test.csv", test_ids), ("train.csv", train_ids), ("val.csv", val_ids)):
        with open(os.path.join(folder, fn), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["isic_id", "split"])
            for i in sub:
                w.writerow([i, fn[:-4]])
    with open(os.path.join(folder, "img_metadata.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["isic_id", "patient_id", "lesion_id"])
        for i in ids:
            w.writerow([i, patient.get(i, ""), lesion.get(i, "")])


def save_ima_npz(path, n_te):
    X = np.zeros((len(n_te), 3, 8, 8), np.uint8)
    A = np.zeros((len(n_te), 5, 8, 8), bool)
    sp = (X, A, np.asarray(n_te, np.uint8), None)
    fs._save_dataset(path, dict(name="ima", C=3, H=8, W=8, Amax=5), {"tr": sp, "va": sp, "te": sp})


def test_leak_flags():
    dd, raw, zen = os.path.join(TMP, "d1"), os.path.join(TMP, "raw1"), os.path.join(TMP, "zen1")
    ids = [f"ISIC_{i:07d}" for i in range(1, 13)]
    anns = {i: 2 + (k % 3) for k, i in enumerate(ids)}
    # entrenamiento: 1-3 (IP_0, IP_0, IP_0; IL_0, IL_0, IL_1); validación: 4 (IP_1, IL_1)
    # prueba 5-12: IP_1 (5, 6: comparten paciente), IP_2, sin paciente (8, con IL_3), ...; 7 comparte lesión IL_... no
    patient = {i: f"IP_{k // 3}" for k, i in enumerate(ids) if k != 7}
    lesion = {i: f"IL_{k // 2}" for k, i in enumerate(ids)}
    lesion["ISIC_0000009"] = "IL_1"  # la 9 (paciente IP_2, nuevo) comparte la lesión IL_1 de entrenamiento
    fake_zenodo(zen, ids[4:], ids[:3], ids[3:4], anns, patient, lesion)
    fs.IMA_URL = os.path.join(zen, "{f}")
    fs._isic_patient_lesion = lambda i, tries=3: ("", "")
    os.makedirs(dd, exist_ok=True)
    save_ima_npz(os.path.join(dd, "ima.npz"), [anns[i] for i in ids[4:]])
    fs.prepare_groups(["ima"], dd, raw_dir=raw)
    g = fs.load_groups(dd, "ima")
    assert g and g["meta"]["fuga"]["paciente"] == 2 and g["meta"]["fuga"]["lesion"] == 1, g["meta"]
    F = fs.ima_leak_flags(dd, raw)
    exp_p = [True, True, False, False, False, False, False, False]  # 5 y 6 (IP_1)
    exp_l = [False, False, False, False, True, False, False, False]  # 9 (IL_1)
    exp_tp = [True, True, True, False, True, True, True, True]  # la 8 no trae paciente
    assert F["comparte_paciente"].tolist() == exp_p, F["comparte_paciente"]
    assert F["comparte_lesion"].tolist() == exp_l, F["comparte_lesion"]
    assert F["tiene_paciente"].tolist() == exp_tp, F["tiene_paciente"]
    assert F["ids"].tolist() == ids[4:]
    m = F["meta"]
    assert m["paciente"] == 2 and m["lesion"] == 1 and m["alguno"] == 3 and m["sin_paciente"] == 1, m
    assert m["coincide_v25"] and m["n_train_val"] == 4 and m["train_con_paciente"] == 4, m
    # caché: no vuelve a leer los CSV
    fs.IMA_URL = os.path.join(TMP, "no_existe", "{f}")
    shutil.rmtree(os.path.join(raw, "ima"))
    F2 = fs.ima_leak_flags(dd, raw)
    assert F2["comparte_paciente"].tolist() == exp_p and F2["meta"]["paciente"] == 2
    # grupos en otro orden que los CSV: se detiene sin guardar nada
    fs.IMA_URL = os.path.join(zen, "{f}")
    gp = fs.groups_path(dd, "ima")
    with np.load(gp) as z:
        arrs = {k: z[k] for k in z.files}
    arrs["te_paciente"] = arrs["te_paciente"][::-1].copy()
    arrs["te_lesion"] = arrs["te_lesion"][::-1].copy()
    np.savez(gp, **arrs)
    try:
        fs.ima_leak_flags(dd, raw, force=True)
        raise AssertionError("debió detenerse")
    except RuntimeError as e:
        assert "no coincide" in str(e), e
    ok("ima_leak_flags")


def _cmp(a, b, keys=("diff", "lo", "hi", "p", "p_holm")):
    for k in keys:
        if k in a or k in b:
            assert abs(a[k] - b[k]) < 1e-12, (k, a[k], b[k], a.get("config"), a.get("metric"))


def test_sensitivity():
    if not os.path.isdir(os.path.join(E2E, "root", "runs", "ima")):
        print(f"(sin corridas del e2e en {E2E}: me salto test_sensitivity)")
        return
    root, dd, raw, zen = (os.path.join(TMP, x) for x in ("root", "d2", "raw2", "zen2"))
    shutil.copytree(os.path.join(E2E, "root", "runs", "ima"), os.path.join(root, "runs", "ima"))
    # los modelos del e2e (30 iteraciones) dan casi lo mismo: se agrega ruido distinto por corrida a las métricas por
    # imagen para que las diferencias no sean todas 0 y la prueba sirva
    rng0 = np.random.default_rng(11)
    for p in sorted(glob.glob(os.path.join(root, "runs", "ima", "*", "perimage*.npz"))):
        with np.load(p) as z:
            arrs = {k: z[k] for k in z.files}
        off = 0.01 * (sum(map(ord, os.path.basename(os.path.dirname(p)).split("_s")[0])) % 7)
        for k in arrs:
            if k.startswith("ged"):
                arrs[k] = arrs[k] + off + rng0.normal(0, 0.03, arrs[k].shape)
        np.savez(p, **arrs)
    os.makedirs(dd, exist_ok=True)
    shutil.copy(os.path.join(E2E, "data", "ima.npz"), os.path.join(dd, "ima.npz"))
    with np.load(os.path.join(dd, "ima.npz")) as z:
        n_te = z["n_te"].astype(int)
    n = len(n_te)
    rng = np.random.default_rng(3)
    te = [f"ISIC_{1000 + j:07d}" for j in range(n)]
    tr = [f"ISIC_{2000 + j:07d}" for j in range(30)]
    va = [f"ISIC_{3000 + j:07d}" for j in range(5)]
    anns = {i: int(n_te[j]) for j, i in enumerate(te)}
    anns.update({i: 2 for i in tr + va})
    patient, lesion = {}, {}
    for j, i in enumerate(tr + va):
        patient[i], lesion[i] = f"IP_T{j // 2}", f"IL_T{j}"
    for j, i in enumerate(te):
        u = rng.random()
        if u < 0.25:  # comparte paciente con entrenamiento
            patient[i], lesion[i] = f"IP_T{int(rng.integers(0, 15))}", f"IL_X{j}"
        elif u < 0.35:  # sin paciente, comparte lesión
            lesion[i] = f"IL_T{int(rng.integers(0, 30))}"
        elif u < 0.6:  # sin paciente ni lesión
            pass
        else:  # paciente nuevo (de a dos imágenes por paciente)
            patient[i], lesion[i] = f"IP_N{j // 2}", f"IL_N{j}"
    fake_zenodo(zen, te, tr, va, anns, patient, lesion)
    fs.IMA_URL = os.path.join(zen, "{f}")
    fs._isic_patient_lesion = lambda i, tries=3: ("", "")
    # lo que habría escrito el análisis de la v2.5 (pruebas_grupos.json), para que «todas» se compare con eso
    fs.prepare_groups(["ima"], dd, raw_dir=raw)
    rows_v25 = fs.collect(root)
    agg_v25, best_v25 = fs.aggregate(rows_v25), fs.best_k_refs(rows_v25)
    mech_v25 = fs.mechanism(rows_v25, agg_v25, best_v25)
    gt_v25 = fs.grouped_tests(rows_v25, {"ima": fs.load_groups(dd, "ima")}, best_v25, mech_v25)
    os.makedirs(os.path.join(root, "analisis"), exist_ok=True)
    with open(os.path.join(root, "analisis", "pruebas_grupos.json"), "w") as f:
        json.dump(gt_v25, f, indent=1, default=fs._json_default)
    res = fs.ima_sensitivity(root, dd, raw_dir=raw)
    assert not fs._PERIMAGE_MASK, fs._PERIMAGE_MASK
    assert res["v25"] and res["v25"]["ok"] and res["v25"]["n"] == len(gt_v25), res["v25"]
    # si la v2.5 hubiera dado otra cosa, lo dice
    bad = [dict(t) for t in gt_v25]
    bad[0]["lo"] += 0.001
    with open(os.path.join(root, "analisis", "pruebas_grupos.json"), "w") as f:
        json.dump(bad, f, indent=1, default=fs._json_default)
    chk = fs._sens_check_v25(res, os.path.join(root, "analisis", "pruebas_grupos.json"))
    assert chk and not chk["ok"] and "no reproduce" in chk["txt"], chk
    res = fs.ima_sensitivity(root, dd, raw_dir=raw, n_boot=500)  # (más rápido para lo que sigue)
    assert not fs._PERIMAGE_MASK, fs._PERIMAGE_MASK
    out = os.path.join(root, "analisis")
    md = open(os.path.join(out, "sensibilidad_ima.md")).read()
    js = json.load(open(os.path.join(out, "sensibilidad_ima.json")))
    assert [S["key"] for S in js["subsets"]] == ["todas", "sin_paciente", "sin_paciente_lesion", "verificadas"]
    for s_ in ("## Subconjuntos", "## Caminito contra cada rival", "## Controles del mecanismo", "## Lectura",
               "Regla fijada antes de correr", "Flow-SSN"):
        assert s_ in md, s_
    F = fs.ima_leak_flags(dd, raw)
    n_eval = res["n_eval"]
    assert 0 < n_eval <= n
    masks = {"todas": np.ones(n, bool), "sin_paciente": ~F["comparte_paciente"],
             "sin_paciente_lesion": ~(F["comparte_paciente"] | F["comparte_lesion"]),
             "verificadas": F["tiene_paciente"] & ~F["comparte_paciente"] & ~F["comparte_lesion"]}
    by = {S["key"]: S for S in res["subsets"]}
    for k, m in masks.items():
        assert by[k]["n_images"] == int(m[:n_eval].sum()), (k, by[k]["n_images"], int(m[:n_eval].sum()))
    # «todas» = las pruebas de siempre, sin máscara
    rows = fs.collect(root, datasets=["ima"])
    agg = fs.aggregate(rows)
    best = fs.best_k_refs(rows)
    ref = best.get("ima", fs.REF)
    t0 = fs.paired_tests(rows, metrics=["ged100", "ged16"], n_boot=500, ref_by_ds={"ima": ref})
    mech0 = fs.mechanism(rows, agg, best, n_boot=500)
    g0 = fs.grouped_tests(rows, {"ima": fs.load_groups(dd, "ima")}, best, mech0, n_boot=500)
    A = {(t["config"], t["metric"]): t for t in by["todas"]["tests"]}
    for t in t0:
        _cmp(t, A[(t["config"], t["metric"])])
    G = {(t["family"], t["config"], t["metric"]): t for t in by["todas"]["gtests"]}
    for t in g0:
        _cmp(t, G[(t["family"], t["config"], t["metric"])], ("diff", "lo", "hi", "p", "p_holm", "lo_h", "hi_h"))
    M = {(t["control"], t["kind"], t["k"]): t for t in by["todas"]["mech"]}
    for t in mech0["ima"]["tests"]:
        _cmp(t, M[(t["control"], t["kind"], t["k"])])
    assert len(t0) and len(g0) and len(mech0["ima"]["tests"]), (len(t0), len(g0))
    # un subconjunto, a mano: Δ = media sobre sus imágenes del promedio entre semillas
    m = masks["sin_paciente"][:n_eval]
    c = "flowssn"
    a = np.mean([v for v in fs._perimage([r for r in rows if r["config"] == ref], "ged100").values()], 0)
    b = np.mean([v for v in fs._perimage([r for r in rows if r["config"] == c], "ged100").values()], 0)
    t1 = next(t for t in by["sin_paciente"]["tests"] if t["config"] == c and t["metric"] == "ged100")
    assert abs(t1["diff"] - float((a - b)[m].mean())) < 1e-12 and t1["n_images"] == int(m.sum())
    tg1 = next(t for t in by["sin_paciente"]["gtests"] if t["config"] == c and t["metric"] == "ged100"
               and t["family"] == "principal")
    labs = fs.load_groups(dd, "ima")["labels"][:n_eval][m]
    assert tg1["n_groups"] == len(np.unique(labs)), (tg1["n_groups"], len(np.unique(labs)))
    # la misma máscara aplicada a mano a las etiquetas y a las métricas da lo mismo que el subconjunto
    with fs._masked("ima", masks["sin_paciente"]):
        tg2 = fs._grouped_diff([r for r in rows if r["config"] == ref], [r for r in rows if r["config"] == c],
                               "ged100", fs.load_groups(dd, "ima")["labels"][masks["sin_paciente"]], 500)
    assert abs(tg2["diff"] - tg1["diff"]) < 1e-12 and abs(tg2["lo"] - tg1["lo"]) < 1e-12
    assert not fs._PERIMAGE_MASK
    # una máscara más corta que las métricas es un error, no un recorte silencioso
    try:
        with fs._masked("ima", np.ones(n_eval - 1, bool)):
            fs._perimage([r for r in rows if r["config"] == ref], "ged100")
        raise AssertionError("debió fallar")
    except RuntimeError:
        pass
    assert not fs._PERIMAGE_MASK
    print(md[md.index("## Subconjuntos"):])
    ok("ima_sensitivity")


def test_collect_filter():
    if not os.path.isdir(os.path.join(E2E, "root", "runs")):
        return
    allr = fs.collect(os.path.join(E2E, "root"))
    ima = fs.collect(os.path.join(E2E, "root"), datasets=["ima"])
    assert ima and all(r["dataset"] == "ima" for r in ima)
    assert len(ima) == sum(r["dataset"] == "ima" for r in allr)
    ok("collect(datasets=...)")


if __name__ == "__main__":
    for fn in (test_leak_flags, test_collect_filter, test_sensitivity):
        fn()
    print(f"\nTODAS OK ({len(OK)}): {', '.join(OK)}")
    shutil.rmtree(TMP, ignore_errors=True)
