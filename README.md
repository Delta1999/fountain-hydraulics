# Fountain hydraulics — ¿funcionará de verdad la fuente con esa bomba?

![Fuente](docs/img/render_hero.png)

| Vista | Sección (canales y depósito interiores) |
|---|---|
| ![Vista tres cuartos](docs/img/render_three_quarter.png) | ![Sección](docs/img/render_section_3q.png) |

*English summary: a Python script that measures the real geometry of a 3D-printed tabletop fountain from its final STL and solves the pump–reservoir operating point (linear pump curve, orifice flow bounded by three models, Darcy–Weisbach losses, weir overflow, jet breakup, start/stop volumes). It flags drip irregularity, water touching the ceiling and an under-submerged pump before anything is printed.*

## Contexto


Script de Python que analiza el comportamiento hidráulico de una fuente decorativa
impresa en 3D (una "consola-fuente" de sobremesa estilo estadio, generada por código) alimentada por una
**bomba sumergible USB de 95 L/h**. Responde a la pregunta: *¿funcionará de verdad
con esa bomba, o la lluvia gotea mal, el agua toca el techo o la bomba queda al aire?*

## Qué hace

1. **Mide la geometría real** sobre la malla STL final (con `trimesh` y `shapely`):
   área de la lámina libre del tanque, del depósito superior y del pozo del vertedero,
   longitud/sección del canal de alimentación (sección en lágrima) y del rebosadero.
2. **Resuelve el punto de funcionamiento bomba ↔ depósito** por bisección, con la
   curva de la bomba modelada como lineal `Q = Q0·(1 − H/Hmax)`, barriendo
   `Hmax` = 0,5 / 0,8 / 1,1 m (rango típico de bombas USB de 80–120 L/h).
3. **Calcula el caudal de la lluvia** (orificios) con tres modelos que dan una horquilla:
   - **T** — Torricelli con Cd 0,62: cota **superior**.
   - **C** — Torricelli con contrapresión capilar del chorro (2σ/d): estimación **central**.
   - **D** — goteo de Tate a 3 gotas/s: cota **inferior**.
4. **Pérdidas de carga** en el tubo de silicona y el canal impreso: Darcy–Weisbach con
   Blasius, rugosidad FDM, codos a inglete, ensanchamiento y salida.
5. **Rebosadero**: caudal del vertedero de pared delgada (`Q = Cd·L·h^1,5`, con factor
   de cresta oblicua) y capacidad de la boca del canal en lámina libre y ahogada.
6. **Chorro de lluvia**: velocidad de salida, número de Weber, longitud de rotura en
   gotas (Grant & Middleman) y velocidad de impacto en la rejilla.
7. **Arranque y parada**: tiempo de cebado, agua del tanque, volumen que queda colgado
   por el menisco al parar y cuánto sube el nivel si se rellena con la bomba en marcha.

En cada punto de funcionamiento avisa de problemas: columna < 1,3× la retención
capilar (goteo irregular), lámina tocando el techo (se tapona la ventilación),
bomba poco sumergida o bomba que no llega a la altura.

## Uso

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt   # probado con Python 3.14
.venv/bin/python hydraulics.py --mesh ruta/a/stadium_fountain_body_final.stl [--q0 95]
FOUNTAIN_MODULE=otro_generador python3 hydraulics.py    # por defecto build_stadium_fountain_v2
```

- `--q0`: caudal libre de la bomba en L/h (por defecto 95).
- `--mesh`: STL final del cuerpo.

## Salidas

- `output_v2/hidraulica_95Lh.json` — todos los resultados en bruto.
- `output_v2/hidraulica_95Lh.md` — informe legible. Se incluyen en el repositorio como **resultado de referencia**.

## Dependencias y qué falta

- `numpy`, `scipy`, `scikit-image`, `trimesh`, `shapely`, `networkx`, `rtree` (ver `requirements.txt`).
- El script importa el generador (`build_stadium_fountain_v2.py` + `build_stadium.py` + `ref/profiles.json`, incluidos) para leer sus parámetros, y necesita `output_v2/stadium_fountain.json` (campo `checks`, incluido) y el STL final.
- **El STL (≈45 MB) no está en el repositorio.** Se obtiene con el generador (`build_stadium_fountain_v2.py`); esa regeneración no se ha vuelto a probar al preparar este repo.

## Hipótesis a tener en cuenta

Agua a 20 °C; curva de bomba lineal supuesta (la ficha solo da el caudal libre);
coeficientes (Cd orificio 0,62, Cd vertedero 1,84, rendimiento de cresta oblicua 0,85,
rugosidad FDM ×1,5) tomados de criterios de WORMHOLE y literatura estándar, sin
calibrar aún con medidas reales.

## Licencia y análisis

MIT. Valoración técnica, verificación y limitaciones en [`docs/ANALISIS.md`](docs/ANALISIS.md).
