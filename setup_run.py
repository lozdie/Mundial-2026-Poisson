#!/usr/bin/env python3

import subprocess, sys, os, argparse

# ── 1. dependencias ──────────────────────────────────────────────────────────
PKGS = ["pandas", "numpy", "scipy", "statsmodels", "pymc", "arviz"]

def install_deps():
    print("=== Instalando dependencias ===")
    subprocess.check_call([sys.executable, "-m", "pip", "install"] + PKGS)
    print("OK\n")

# ── 2. data de resultados ────────────────────────────────────────────────────
DATA_URL  = "https://raw.githubusercontent.com/martj42/international_results/master/results.csv"
DATA_PATH = os.path.join(os.path.dirname(__file__), "results.csv")

def download_data():
    if os.path.exists(DATA_PATH):
        import pandas as pd
        n = len(pd.read_csv(DATA_PATH))
        print(f"results.csv ya existe ({n} partidos). Saltando descarga.")
        return
    print("=== Descargando results.csv (~49k partidos históricos) ===")
    import urllib.request
    urllib.request.urlretrieve(DATA_URL, DATA_PATH)
    import pandas as pd
    print(f"Descargado: {len(pd.read_csv(DATA_PATH))} partidos\n")

# ── 3. parchear core.py y build_hier.py para usar path local ─────────────────
def patch_data_path():
    """Reemplaza DATA='/tmp/results.csv' por el path local en todos los scripts."""
    scripts = ["core.py", "build_hier.py", "model.py", "validate.py",
               "backtest.py", "pipeline.py", "bayes_size.py"]
    for s in scripts:
        if not os.path.exists(s): continue
        txt = open(s).read()
        if "/tmp/results.csv" in txt:
            new = txt.replace('DATA="/tmp/results.csv"', f'DATA="{DATA_PATH}"')
            new = new.replace("DATA='/tmp/results.csv'", f"DATA='{DATA_PATH}'")
            # también reemplaza el path hardcodeado en líneas sueltas
            new = new.replace('"/tmp/results.csv"', f'"{DATA_PATH}"')
            new = new.replace("'/tmp/results.csv'", f"'{DATA_PATH}'")
            open(s, "w").write(new)
            print(f"  patched: {s}")
    # también parchea build_hier.py que usa pd.read_csv directamente
    for s in scripts:
        if not os.path.exists(s): continue
        txt = open(s).read()
        if "/tmp/results.csv" in txt:
            open(s,"w").write(txt.replace("/tmp/results.csv", DATA_PATH))
            print(f"  re-patched: {s}")
    print("Paths parchados OK\n")

# ── 4. construir la posterior bayesiana ──────────────────────────────────────
POSTERIOR = "hier_posterior.npz"

def build_posterior():
    if os.path.exists(POSTERIOR):
        print(f"{POSTERIOR} ya existe. Saltando build_hier.py")
        print("  (borra hier_posterior.npz si quieres reentrenar)\n")
        return
    print("=== Entrenando modelo bayesiano jerárquico ===")
    print("  Esto toma ~3-5 min con 4 cadenas. Es solo una vez.")
    subprocess.check_call([sys.executable, "build_hier.py", "750", "1000"])
    print("Posterior guardada en hier_posterior.npz\n")

# ── 5. correr el simulador integrado ─────────────────────────────────────────
def run_sim():
    print("=== Corriendo simulador integrado del Mundial 2026 ===")
    subprocess.check_call([sys.executable, "integrated_sim.py"])

# ── main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--solo-sim", action="store_true",
                    help="Solo corre el sim (asume que ya tienes todo instalado)")
    args = ap.parse_args()
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    if args.solo_sim:
        run_sim()
    else:
        install_deps()
        download_data()
        patch_data_path()
        build_posterior()
        run_sim()