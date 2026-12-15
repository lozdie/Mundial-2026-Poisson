"""
1_actualizar_data.py
─────────────────────────────────────────────────────────────────
PASO 1 del flujo semanal: bajar la versión más reciente de resultados
internacionales (incluye los partidos del Mundial ya jugados).

Por qué: el modelo usa decaimiento temporal con vida media de 2 años,
así que un partido de ESTA semana entra con el peso máximo posible
(w=1.0). Cada jornada que se juega es información nueva y muy pesada
para el modelo — por eso vale la pena re-bajar el CSV cada semana.

Corre esto cada vez que se termine una jornada, ANTES de reentrenar.
─────────────────────────────────────────────────────────────────
"""
import urllib.request
import pandas as pd
import os

URL = "https://raw.githubusercontent.com/martj42/international_results/master/results.csv"
PATH = "results.csv"

print("Descargando dataset actualizado de partidos internacionales...")
urllib.request.urlretrieve(URL, PATH)

df = pd.read_csv(PATH, parse_dates=["date"])
print(f"\nTotal de partidos en el dataset: {len(df)}")
print(f"Último partido con resultado: {df.dropna(subset=['home_score']).date.max().date()}")

# Mostrar específicamente los partidos del Mundial 2026 ya jugados,
# para que verifiques visualmente que la actualización trajo lo nuevo
wc = df[(df.date >= "2026-06-01") & df.home_score.notna()]
print(f"\nPartidos de selecciones en junio 2026 con resultado: {len(wc)}")
if len(wc):
    print(wc[["date","home_team","away_team","home_score","away_score"]]
          .tail(20).to_string(index=False))

print(f"\n✓ {PATH} actualizado. Siguiente paso: 2_reentrenar.py")