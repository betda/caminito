"""Prueba de punta a punta de la v2.5 en CPU con el preset 'prueba' (datos sintéticos, sin internet)."""
import glob
import json
import os
import shutil
import sys
import tempfile
import time

import numpy as np

TMP = tempfile.mkdtemp(prefix="v25_e2e_")
os.environ["FLOWSEG_WORK_DIR"] = os.path.join(TMP, "work")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # flowseg.py is in the repository root
import flowseg as fs  # noqa: E402

DATA, ROOT = os.path.join(TMP, "data"), os.path.join(TMP, "root")
t_start = time.time()
p = fs.prepare_synth(DATA, n_train=256, n_val=48, n_test=40, H=64)
shutil.copy(p, os.path.join(DATA, "ima.npz"))  # segundo "dataset" (los mismos datos) para la extensión DDP
PATHS = {"synth": p, "ima": os.path.join(DATA, "ima.npz")}
data = {k: fs.Data(v) for k, v in PATHS.items()}
PLAN = {"synth": ["cam_dec", "fm", "flowssn", "unet", "ssn", "cam_d0_shared", "cam_d0x4", "cam_dec_rev"],
        "ima": ["cam_dec", "flowssn", "cam_d0_shared"]}
EX = {"val_images": 8, "max_test": 20}  # (más rápido en CPU)
for ds, ms in PLAN.items():
    for s in (0, 1):
        for m in ms:
            st = fs.run_experiment(m, ds, s, data[ds], ROOT, preset="prueba", extra=EX)
            assert st == "terminado", (ds, m, s, st)
print(f"\n== corridas listas ({time.time() - t_start:.0f} s)")

# 1) val_T.json en FM y Flow-SSN, con los T que se evalúan en prueba
for ds in PLAN:
    for s in (0, 1):
        if "fm" in PLAN[ds]:
            vf = json.load(open(os.path.join(ROOT, "runs", ds, f"fm_s{s}", "val_T.json")))
            assert sorted(map(int, vf)) == [1, 2, 4, 8, 16], vf
            assert fs.run_state(ROOT, ds, "fm", s, "prueba", EX)[0] == "hecho"
        vs = json.load(open(os.path.join(ROOT, "runs", ds, f"flowssn_s{s}", "val_T.json")))
        assert sorted(map(int, vs)) == [10, 50], vs
        assert not os.path.exists(os.path.join(ROOT, "runs", ds, f"cam_dec_s{s}", "val_T.json"))
print("ok val_T.json")

# 2) una corrida "de la v2.4" (sin val_T.json): solo calcula el GED de validación, no reentrena ni re-evalúa
rd = os.path.join(ROOT, "runs", "synth", "fm_s0")
os.remove(os.path.join(rd, "val_T.json"))
mt = {f: os.path.getmtime(os.path.join(rd, f)) for f in ("best.pt", "results.json", "results_T16.json")}
st, info = fs.run_state(ROOT, "synth", "fm", 0, "prueba", EX)
assert st == "evaluando" and "GED de validación con T = 1, 2, 4, 8, 16" in info, (st, info)
assert fs.run_experiment("fm", "synth", 0, data["synth"], ROOT, preset="prueba", extra=EX) == "terminado"
assert all(os.path.getmtime(os.path.join(rd, f)) == t for f, t in mt.items())
assert os.path.exists(os.path.join(rd, "val_T.json"))
# sin train_done.json (como algunas corridas viejas): tampoco reentrena
rd = os.path.join(ROOT, "runs", "synth", "flowssn_s1")
os.remove(os.path.join(rd, "val_T.json"))
os.remove(os.path.join(rd, "train_done.json"))
mt = os.path.getmtime(os.path.join(rd, "best.pt"))
n_log = len(open(os.path.join(rd, "log.txt")).read().splitlines())
assert fs.run_experiment("flowssn", "synth", 1, data["synth"], ROOT, preset="prueba", extra=EX) == "terminado"
new = open(os.path.join(rd, "log.txt")).read().splitlines()[n_log:]
assert os.path.getmtime(os.path.join(rd, "best.pt")) == mt and not any("iteraciones" in x for x in new), new
assert fs.run_experiment("flowssn", "synth", 1, data["synth"], ROOT, preset="prueba", extra=EX) == "hecho"
print("ok corridas viejas: solo val_T, sin reentrenar")

# 3) cola, estado y estimación (con una corrida sin val_T); luego run_parallel la completa en un proceso aparte
os.remove(os.path.join(ROOT, "runs", "ima", "flowssn_s1", "val_T.json"))
q = [("ima", "flowssn", 1), ("ima", "flowssn", 0), ("ima", "cam_d0_shared", 1)]
rows = fs.status(ROOT, q, "prueba", EX)
assert [r[3] for r in rows] == ["evaluando", "hecho", "hecho"], rows
h = fs.estimate_hours(ROOT, q, "prueba", EX)
assert h > 0
fs.run_parallel(q, ROOT, PATHS, "prueba", extra=EX, workers="1")
assert os.path.exists(os.path.join(ROOT, "runs", "ima", "flowssn_s1", "val_T.json"))
print("ok run_parallel")

# 4) grupos (sintéticos) y análisis completo
fs.prepare_groups(["synth", "refuge"], DATA)
g = fs.load_groups(DATA, "synth")
assert g and g["level"] == "sintetico" and len(g["labels"]) == 40
res = fs.analyze(ROOT, show=False, data_dir=DATA)
out = res["outdir"]
for f in ("claims.md", "pasos_baselines.md", "estadistica_grupos.md", "mecanismo.md", "pruebas_grupos.json",
          "protocolo.md", "tabla_mecanismo.tex"):
    assert os.path.exists(os.path.join(out, f)), f
cl = open(os.path.join(out, "claims.md")).read()
for s_ in ("Rivales con su número de pasos elegido en validación", "Robustez: bootstrap por paciente o serie",
           "Controles del mecanismo", "Extensión (v2.5"):
    assert s_ in cl, s_
gm = open(os.path.join(out, "estadistica_grupos.md")).read()
assert "grupo sintético" in gm and "imagen (sin grupos)" in gm, gm[:2000]
pb = open(os.path.join(out, "pasos_baselines.md")).read()
assert "★" in pb and "FM estándar" in pb and "Flow-SSN" in pb
pr = open(os.path.join(out, "protocolo.md")).read()
assert "Pasos de los rivales iterados (v2.5)" in pr and "Dependencia entre imágenes (v2.5)" in pr
print(open(os.path.join(out, "pasos_baselines.md")).read())
print(open(os.path.join(out, "estadistica_grupos.md")).read()[:6000])
print(cl[cl.index("# Rivales"):])
gt = json.load(open(os.path.join(out, "pruebas_grupos.json")))
fam = {(t["dataset"], t["family"]) for t in gt}
assert ("synth", "principal") in fam and ("synth", "mecanismo") in fam and ("ima", "mecanismo") in fam, fam
# las familias de Holm coinciden con las de claims.md: mismas configuraciones por dataset y métrica
tk = [t for t in res["tests"] if t["ref"] == res["best_refs"].get(t["dataset"], fs.REF) and t["metric"] == "ged100"]
gk = [t for t in gt if t["family"] == "principal" and t["metric"] == "ged100"]
assert {(t["dataset"], t["config"]) for t in gk} == {(t["dataset"], t["config"]) for t in tk} or not tk
print("ok análisis")

# 5) figura cualitativa, con GPU o CPU
fq = fs.fig_qualitative(ROOT, data_paths=PATHS)
assert set(fq) == {"synth", "ima"}, fq
for ds in fq:
    assert os.path.exists(os.path.join(out, "figs_en", f"{ds}_8_qualitative.png"))
    assert os.path.exists(os.path.join(out, "figs_en", f"{ds}_8_qualitative.pdf"))
    assert os.path.exists(os.path.join(out, "figs", f"{ds}_8_cualitativa.png"))
assert os.path.exists(os.path.join(out, "cualitativa.md"))
# sin rutas locales (entorno de CPU): lee de la carpeta de datos
fq2 = fs.fig_qualitative(ROOT, data_dir=DATA, datasets=["synth"])
assert fq2["synth"]["idx"] == fq["synth"]["idx"]
print("ok figura cualitativa")

print(f"\nE2E OK en {time.time() - t_start:.0f} s · resultados en {ROOT}")
print("TMP=" + TMP)
