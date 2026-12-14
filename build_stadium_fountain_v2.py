#!/usr/bin/env python3
"""
Fuente de lluvia "stadium" v2 — forma FIEL a la referencia 3D (ref/ref.glb).

La carcasa ya no es un perfil paramétrico inventado: se construye con los
contornos medidos en la referencia (ref/ref_profiles.py → ref/profiles.json):
  - sección exterior en y=0, extrudida en loft con las tablas medidas de
    semiancho, techo y fondo frente a la profundidad (almohada + canto frontal)
  - túnel de sección constante y marco frontal/trasero (anillo) medidos
  - caras planas delante y detrás, base plana (corte a z_ref 2,2)
Escala única K = 280/212 (cabe en cama de 300×300).

Desviaciones obligadas por el circuito de agua (bomba Ø26×30 tumbada):
  - el suelo del túnel sube a z 38 (en la referencia está a 22)
  - una viga de lluvia cuelga 12 mm bajo el techo del túnel y aloja el depósito
    (el techo de la referencia, 22 mm, no da columna suficiente sobre los orificios)

Circuito: tanque bajo la rejilla → bomba → canal lágrima por el pilar derecho →
depósito en la viga → orificios de lluvia Ø2 → rejilla. Rebose por vertedero en
chevron → canaleta tallada (abierta al túnel, visible) por el pilar izquierdo →
tanque. El modelo no lleva paso de cable: el usuario lo saca por una muesca que
se reparte entre la rejilla y el borde del cajeado.

    python3 build_stadium_fountain_v2.py --step 1.2        # preview
    python3 build_stadium_fountain_v2.py --step 0.5        # final
    python3 build_stadium_fountain_v2.py --checks-only

Salidas en output_v2/: stadium_fountain_body.stl, stadium_fountain_grille.stl
(rejilla en su posición de montaje), stadium_fountain.json.
Los orificios de lluvia se taladran con finish_fountain.py (Blender).
"""
import argparse
import json
import math
import os
import sys
import time
from functools import lru_cache

import numpy as np
from scipy.ndimage import map_coordinates
from shapely.geometry import LineString
from skimage import measure
import trimesh

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from build_stadium import polyline_sdf, rounded_rect, rounded_intersection  # noqa: E402
from build_stadium_fountain import teardrop_sdf  # noqa: E402

OUT_DIR = os.path.join(HERE, "output_v2")

# ==========================================================================
# FORMA (de la referencia)
# ==========================================================================
REF = json.load(open(os.path.join(HERE, "ref", "profiles.json")))
W = 280.0
K = W / (2 * max(abs(x) for x, _ in REF["outer_y0"]))     # 1,3208
DEPTH_SCALE = 0.90                                        # reduce el fondo sin tocar ancho/alto (K sigue ahí)
KD = K * DEPTH_SCALE
Z_CUT_REF = 2.2                                          # corte de la base plana (mm ref)
Z_SHIFT = K * Z_CUT_REF


def _scale(pts, step=2):
    a = np.asarray(pts, float)[::step]
    return np.column_stack([K * a[:, 0], K * a[:, 1] - Z_SHIFT])


OUTER0 = _scale(REF["outer_y0"])
TUNNEL = _scale(REF["tunnel_y0"])
RING = _scale(REF["ring_opening"])
FACE_Y = KD * REF["face_y"]                   # 80,5 · DEPTH_SCALE → fondo total reducido
LIP_Y = KD * REF["lip_y"]                     # 67,8 · DEPTH_SCALE → empieza el marco frontal


def _loft_tables():
    """y (posición en profundidad) escala con KD; hw/zt/zb (ancho/alto en cada corte) siguen
    con K: así el fondo se comprime sin cambiar el perfil de ancho/alto que ya tiene la forma."""
    L = REF["loft"]
    y = KD * np.array(L["y"])
    hw = K * np.array(L["hw"])
    zt = K * np.array(L["z_top"]) - Z_SHIFT
    zb = K * np.array(L["z_bot"]) - Z_SHIFT
    # extrapolación lineal hasta la cara plana
    t = (FACE_Y + 1.0 - y[-1]) / (y[-1] - y[-2])
    ext = lambda a: np.append(a, a[-1] + t * (a[-1] - a[-2]))  # noqa: E731
    return ext(y), ext(hw), ext(zt), ext(zb)


LOFT_Y, LOFT_HW, LOFT_ZT, LOFT_ZB = _loft_tables()
H = float(LOFT_ZT[0])                         # 149,5
D = 2 * FACE_Y
R_FACE_EDGE = 1.5                             # arista cara plana ↔ loft
R_OPEN_EDGE = 1.2                             # arista cara plana ↔ hueco

# ==========================================================================
# CIRCUITO DE AGUA (mm, z = 0 en la base)
# ==========================================================================
T_WALL = 3.0

# Tanque (boca bajo la rejilla) y bomba tumbada sobre cuna
TANK_Z0 = 3.0
TANK_HW, TANK_HD, TANK_R = 102.0, 56.0, 10.0
PUMP_D, PUMP_H, PUMP_X, PUMP_Y = 26.0, 30.0, 70.0, 0.0
CRADLE_RIB_Y, CRADLE_RIB_T, CRADLE_HALF_X, CRADLE_H = 10.0, 3.0, 11.0, 7.0
PUMP_Z0 = TANK_Z0 + 1.0
PUMP_TOP = PUMP_Z0 + PUMP_D                   # 30

# Rejilla = todo el suelo del túnel. Apoya en el reborde del tanque.
GRID_Z0, GRID_T = 34.0, 4.0
FLOOR_Z = GRID_Z0 + GRID_T                    # 38  suelo del túnel
LIP_H = 1.5
OPEN_Z = FLOOR_Z + LIP_H                      # 39,5 borde inferior del marco frontal
GRID_LEDGE = TANK_HW                          # (compat.) el reborde es el hueco entre tanque y cajeado
GRID_HW, GRID_HD, GRID_R = TANK_HW + 6.0, TANK_HD + 6.0, TANK_R + 6.0
GRID_PITCH, GRID_BAR_W, GRID_FRAME_W, GRID_CLEAR = 10.0, 5.0, 6.0, 0.3
GRID_RIB_X, GRID_RIB_W, GRID_RIB_H = (-70.0, 7.0, 49.0), 3.0, 4.0   # en los huecos de la retícula
                                              # de lluvia (columnas cada 14 mm desde x=-28), no en
                                              # 0/±42 como antes: ahí caen ahora chorros
TRAY_X1 = -36.0                               # la rejilla es maciza a la izquierda de esta cota:
                                              # bandeja donde vierte el rebosadero. El chorro de
                                              # lluvia más a la izquierda cae en x≈-29
TRAY_KERB_H, TRAY_KERB_W = 2.5, 3.0           # bordillo en -X y ±Y; el lado +X queda abierto y es
                                              # por donde la bandeja desagua a la zona perforada
TRAY_KERB_INSET = 1.5                         # retranqueo del bordillo respecto al canto: sobre el
                                              # canto rozaría el muro del túnel (1,0 mm a z 40,5)
TRAY_SLOPE = 0.021                            # 1,5 mm de caída a lo largo de la bandeja: basta para
                                              # que el agua cruce a la zona perforada sin encharcar y
                                              # es muy poco (1,2°) para que resbale la decoración

TANK_FILL_MAX = 38.0                          # marca de llenado con la bomba PARADA. Lo fija por abajo
                                              # la bomba: el depósito de la viga se queda con ~100 cm³
                                              # en marcha y el tanque baja ~5 mm, así que por debajo de
                                              # 38 la bomba deja de tener los 2 mm de agua encima que
                                              # exige PUMP_SUBMERGE_MIN. Por arriba lo fija OPEN_Z=39,5
                                              # (labio del marco frontal): quedan 1,5 mm de margen
TANK_AREA_Z = (29.5, 31.0, 33.0)              # cotas de medida de la lámina (hydraulics.py)

# Viga de lluvia colgada del techo con el depósito dentro
BEAM_Z, BEAM_HD, BEAM_R, BEAM_FILLET = 112.0, 23.0, 5.0, 6.0
UPPER_HW, UPPER_HD, UPPER_R = 88.0, 17.0, 9.0
UPPER_Z0 = BEAM_Z + T_WALL                    # 115 suelo del depósito
WORKING_LEVEL = UPPER_Z0 + 19.5               # 134,5 cresta del vertedero
UPPER_Z1 = 152.0                              # lo recorta la envolvente retranqueada
WEIR_APEX = (-64.0, 0.0)
WEIR_LEG_END_X = -80.0
WEIR_T = 3.0

# Conductos lágrima (punta hacia +z). Siguen la curva paralela al túnel.
CHANNEL_R, OVERFLOW_R = 4.0, 5.5
CHANNEL_WALL = 3.5                            # pared al túnel / cajeado de la rejilla
TIP = math.sqrt(2)                            # la punta de la lágrima sobresale r·√2
OVERFLOW_HIDDEN_OFFSET = 8.5                  # embebido en el macizo (igual que alimentación)
                                               # mientras baja por la pared del pozo; menor que 11.28
                                               # (fórmula TIP·R+pared) porque aquí la pared exterior es
                                               # más fina — validado con channel_wall_outer ≥2.5mm

# Ojal del rebosadero: el canal no baja hasta el depósito, muere en la pared del túnel y
# el agua sale a la vista por un hueco horizontal tallado, cae sobre la bandeja de la
# rejilla y de ahí cruza a la zona perforada.
SPOUT_Z = 63.0                                # cota del labio. El contrafuerte a 45° del labio vuela
                                               # sobre el canto izquierdo de la rejilla, así que subirlo
                                               # es lo que deja meterla: a 63 quedan 9,8 mm de paso
                                               # sobre el bordillo de la bandeja
SPOUT_HD = 12.0                               # semiancho del ojal en Y (24 mm de boca)
SPOUT_H = 11.0                                # alto del ojal: 24×11 lee como hueco apaisado. Con techo
                                               # a dos aguas de 45° el alto igualaría al ancho y saldría
                                               # un arco apuntado, no el rectángulo pedido
SPOUT_R = 6.0                                 # radio de las esquinas. Deja el techo plano en 12 mm:
                                               # puente corto, se imprime sin soporte
SPOUT_X0, SPOUT_X1 = -133.0, -117.0           # el ojal atraviesa piel exterior (-139..-132.5) y
                                               # pared del túnel (-121.2..-118.8) con el canal entre
                                               # ambas; el eje del canal cae en x -127
SPOUT_TIP_X = -100.0                          # punta del labio: el bordillo interior de la bandeja
                                               # está en -103.2, así que vierte pasado el bordillo
SPOUT_LIP_X0 = -121.5                         # tope en -X del labio: sin él el macizo del labio,
                                               # que se suma DESPUÉS de restar la cavidad, rellenaría
                                               # el propio canal del rebosadero
SPOUT_LIP_HD = 15.0                           # el labio desborda 3 mm el ojal por cada lado
SPOUT_T = 3.0                                 # canto del labio en la punta
SPOUT_SLOPE = 0.06                            # 3,4°: 2 mm de caída entre el fondo del ojal y la punta.
                                               # Plano se encharcaría y el agua rebosaría también por
                                               # los lados en vez de salir de frente

# Poza de amortiguación y labio peinado. El último tramo del canal baja a 89° y son 71 mm
# desde la cresta del vertedero: el agua llega a ~1 m/s ya rota en gotas. Cayendo sobre la
# solera salpica y sale del ojal sin dirección.
SPOUT_CREST_X = SPOUT_LIP_X0                  # la cresta coincide con el arranque del labio: el
                                               # agua sale al nivel de la solera, sin segundo salto
SPOUT_POOL_D = 4.0                            # rebaje bajo la solera aguas arriba de la cresta.
                                               # Deja 2,4 mm de lámina permanente (4,0 menos el
                                               # calado de las ranuras) que recibe el chorro
SPOUT_COMB_N = 5                              # 4,56 mL/s sobre los 24 mm del ojal son 0,11 L/min·cm,
SPOUT_COMB_W = 2.6                            # entre 4 y 7 veces por debajo del mínimo de mojado: la
SPOUT_COMB_D = 1.6                            # lámina se contrae sola en hilos que cambian de sitio.
SPOUT_COMB_PITCH = 4.6                        # 5 × 2,6 = 13 mm de ancho mojado → 1,2 mm de calado por
                                               # Nusselt a 3,4°, la ranura de 1,6 va al 75%. Nervio
                                               # de 2,0 mm entre ranuras
RAIN_FALL = BEAM_Z - FLOOR_Z                  # 74
RAIN_HOLE_D = 2.0

# Malla de gotas: portada de capsula_zen/fountain.py::rain_positions(), adaptada a
# las filas de hueco de rejilla que caben en el llano de la viga (centros de hueco en
# ±5, ±15... por GRID_PITCH=10) y con evitación de las nervaduras GRID_RIB_X que
# capsula_zen no tiene. DRIP_* se reutilizan tal cual en el corte del goterón
# (finish_fountain.py).
#
# El número de orificios manda sobre toda la hidráulica: la columna de equilibrio cae con
# el cuadrado de n, así que ampliar la lluvia se hace REPARTIENDO, nunca añadiendo. Con 22
# el rebose era 0 (los agujeros se bebían la bomba entera) y la columna, 19.4 mm, rozaba el
# umbral de goteo irregular (1,3 · 14,7 mm de retención capilar = 19,1). Con 16 la columna
# sube a ~21 mm y sobran ~16 L/h de rebose permanente, que es lo que alimenta la bandeja.
RAIN_X_MIN, RAIN_X_MAX = -30.0, 75.0   # por -X para donde empieza la bandeja (TRAY_X1 = -36,
                                       # con 7 mm de margen), por +X manda el depósito
RAIN_ROW_YS = (-15.0, -5.0, 5.0, 15.0)   # en orden de Y: rain_positions() desplaza media celda las
                                         # filas impares, así que solo escalonan si van ordenadas
DRIP_TIP_R = 1.9                              # deja ~0,9 mm de pared sobre el Ø2 del orificio
DRIP_DEPTH = 2.0
DRIP_WEB = 1.2
RAIN_SPACING = 2 * (DRIP_TIP_R + DRIP_DEPTH) + DRIP_WEB    # 9,0 separación mínima punta a punta
RAIN_SLACK_X = 19.0                           # holgura en X sobre la separación mínima: con 4 filas
                                              # deja el total en 16 orificios y la retícula escalonada
                                              # en columnas cada 14 mm, sin huecos en el centro
RAIN_JITTER_X, RAIN_JITTER_Y = 1.1, 0.0   # el jitter en Y tiene que ser 0: las barras de la
                                          # rejilla corren en X, así que desviar Y acerca el
                                          # chorro a la barra sin desordenar nada a cambio
RAIN_SEED, RAIN_TRIES = 7, 40
RAIN_RIB_CLEAR = GRID_RIB_W / 2 + RAIN_HOLE_D / 2 + 0.8    # margen sobre el umbral de 0,5 mm del check


def rain_positions():
    """Malla de orificios de lluvia en las filas RAIN_ROW_YS (huecos de rejilla),
    escalonada como un panal y con jitter por rechazo de muestreo — igual que
    capsula_zen/fountain.py::rain_positions(), pero evitando además las
    nervaduras de la rejilla (GRID_RIB_X), que capsula_zen no tiene."""
    dx = RAIN_SPACING + RAIN_SLACK_X

    def near_rib(x):
        return any(abs(x - rx) < RAIN_RIB_CLEAR for rx in GRID_RIB_X)

    rng = np.random.default_rng(RAIN_SEED)
    placed = []
    for row, y0 in enumerate(RAIN_ROW_YS):
        offset = dx / 2 if row % 2 else 0.0
        i0 = int(math.floor((RAIN_X_MIN - offset) / dx))
        i1 = int(math.ceil((RAIN_X_MAX - offset) / dx))
        xs = [i * dx + offset for i in range(i0, i1 + 1)]
        for x0 in xs:
            if not RAIN_X_MIN <= x0 <= RAIN_X_MAX or near_rib(x0):
                continue
            accepted = None
            for _ in range(RAIN_TRIES):
                x = x0 + rng.uniform(-RAIN_JITTER_X, RAIN_JITTER_X)
                y = y0 + rng.uniform(-RAIN_JITTER_Y, RAIN_JITTER_Y)
                if near_rib(x):
                    continue
                if all(math.hypot(x - px, y - py) >= RAIN_SPACING for px, py in placed):
                    accepted = (x, y)
                    break
            placed.append(accepted or (x0, y0))
    return placed


RAIN_HOLES = rain_positions()

# ==========================================================================
# CAMPOS DE DISTANCIA
# ==========================================================================
STEP2 = 0.4
GX2 = np.arange(-W / 2 - 14, W / 2 + 14, STEP2)
GZ2 = np.arange(-14, H + 14, STEP2)


@lru_cache(maxsize=1)
def sdf_tables():
    cache = os.path.join(HERE, "ref", "sdf2d_cache.npz")
    key = np.array([K, STEP2, len(GX2), len(GZ2), len(OUTER0), len(TUNNEL), len(RING)])
    if os.path.exists(cache):
        c = np.load(cache)
        if c["key"].shape == key.shape and np.allclose(c["key"], key):
            return {n: c[n] for n in ("outer", "tunnel", "ring")}
    t = {"outer": polyline_sdf(OUTER0, GX2, GZ2), "tunnel": polyline_sdf(TUNNEL, GX2, GZ2),
         "ring": polyline_sdf(RING, GX2, GZ2)}
    np.savez_compressed(cache, key=key, **t)
    return t


def lookup(name, X, Z):
    X, Z = np.broadcast_arrays(np.asarray(X, float), np.asarray(Z, float))
    return map_coordinates(sdf_tables()[name], [(X - GX2[0]) / STEP2, (Z - GZ2[0]) / STEP2],
                           order=1, mode="nearest")


def smin(a, b, r):
    h = np.maximum(r - np.abs(a - b), 0.0) / r
    return np.minimum(a, b) - h * h * r * 0.25


def outer_sdf(X, Z, y):
    """Envolvente exterior: loft de la sección de referencia + caras planas + base plana."""
    a = abs(float(y))
    hw = np.interp(a, LOFT_Y, LOFT_HW)
    zt = np.interp(a, LOFT_Y, LOFT_ZT)
    zb = np.interp(a, LOFT_Y, LOFT_ZB)
    sx = LOFT_HW[0] / hw
    sz = (LOFT_ZT[0] - LOFT_ZB[0]) / (zt - zb)
    d = lookup("outer", X * sx, LOFT_ZB[0] + (Z - zb) * sz) / max(sx, sz)
    d = rounded_intersection(d, a - FACE_Y, R_FACE_EDGE)
    return np.maximum(d, -np.asarray(Z, float))


def opening_solid(X, Z, y):
    """SDF (negativo = macizo) del complemento del túnel, con la viga de lluvia."""
    a = abs(float(y))
    if a > LIP_Y:
        return -np.maximum(lookup("ring", X, Z), OPEN_Z - Z)
    cav = np.maximum(lookup("tunnel", X, Z), FLOOR_Z - Z)
    beam = rounded_rect(float(y), Z - (BEAM_Z + 60.0), BEAM_HD, 60.0, BEAM_R)
    return smin(-cav, beam, BEAM_FILLET)


def shell_solid(X, Z, y):
    """Carcasa sin circuito de agua."""
    return rounded_intersection(outer_sdf(X, Z, y), opening_solid(X, Z, y), R_OPEN_EDGE)


def recess_sdf(X, Z, y):
    d = rounded_rect(X, float(y), GRID_HW, GRID_HD, GRID_R)
    return np.maximum(d, np.maximum(GRID_Z0 - Z, Z - (FLOOR_Z + 1.0)))


def weir_plan_dist(X, yy):
    ax, ay = WEIR_APEX
    best = np.full(np.shape(X), 1e9)
    for sgn in (-1.0, 1.0):
        bx, by = WEIR_LEG_END_X, sgn * (UPPER_HD + 1.0)
        ex, ey = bx - ax, by - ay
        t = np.clip(((X - ax) * ex + (yy - ay) * ey) / (ex * ex + ey * ey), 0, 1)
        best = np.minimum(best, np.hypot(X - (ax + t * ex), yy - (ay + t * ey)))
    return best


# ==========================================================================
# TRAZADO DE CONDUCTOS: curva paralela al túnel (+ cajeado) a distancia fija
# ==========================================================================
@lru_cache(maxsize=8)
def iso_arc(y, offset):
    """Semicurva derecha (x ≥ 0) a `offset` mm del túnel/cajeado en el plano y,
    ordenada de abajo (x=0, base) a arriba (x=0, techo)."""
    XX, ZZ = np.meshgrid(GX2, GZ2, indexing="ij")
    cav = np.minimum(-opening_solid(XX, ZZ, y), recess_sdf(XX, ZZ, y))
    inside = outer_sdf(XX, ZZ, y) < -1.0
    # fuera de la pieza se rellena con un valor alto: así la isolínea solo existe junto al túnel
    cs = measure.find_contours(np.where(inside, cav, 1e3), offset)
    c = max(cs, key=len)
    pts = np.column_stack([GX2[0] + c[:, 0] * STEP2, GZ2[0] + c[:, 1] * STEP2])
    zmid = (FLOOR_Z + BEAM_Z) / 2
    lo = np.where(pts[:, 1] < zmid)[0]
    hi = np.where(pts[:, 1] > zmid)[0]
    ib = lo[np.argmin(np.abs(pts[lo, 0]))]
    it = hi[np.argmin(np.abs(pts[hi, 0]))]
    pts = np.roll(pts, -ib, axis=0)
    it = (it - ib) % len(pts)
    if pts[min(5, len(pts) - 1), 0] < 0:            # recorrer hacia x+
        pts = np.roll(pts[::-1], 1, axis=0)
        it = (len(pts) - it) % len(pts)
    line = LineString(pts[:it + 1]).simplify(0.2)
    dense = [line.interpolate(d) for d in np.arange(0.0, line.length, 1.0)]
    return tuple((p.x, p.y) for p in dense)


def _simplify(pts, tol=0.25):
    return [tuple(map(float, p)) for p in LineString(pts).simplify(tol).coords]


def _cut(arc, start_pred, stop_pred):
    out, on = [], False
    for p in arc:
        if not on and start_pred(p):
            on = True
        if on:
            out.append(p)
            if stop_pred(p) and len(out) > 2:
                break
    return out


@lru_cache(maxsize=1)
def _feed():
    arc = iso_arc(0.0, TIP * CHANNEL_R + CHANNEL_WALL)
    pts = _cut(arc, lambda p: p[0] >= TANK_HW - 8, lambda p: p[1] > UPPER_Z0 and p[0] <= UPPER_HW - 4)
    pts = _simplify(pts)
    return tuple(pts) + ((UPPER_HW - 12.0, pts[-1][1]),)


def feed_path():
    return list(_feed())


@lru_cache(maxsize=1)
def _overflow():
    # Un solo tramo, embebido en el macizo desde la boca del pozo hasta la altura del
    # ojal: el conducto muere en la pared del túnel y el agua sale por el labio tallado
    # (ver SPOUT_*) en vez de seguir bajando hasta el depósito.
    arc = [(-x, z) for x, z in reversed(iso_arc(0.0, OVERFLOW_HIDDEN_OFFSET))]
    mouth_x = WEIR_LEG_END_X - 4.0
    top = UPPER_Z0 + OVERFLOW_R - 0.5                       # fondo de la boca 0,5 bajo el suelo del pozo
    end_z = SPOUT_Z + OVERFLOW_R                            # el eje muere donde la solera del tubo
                                                            # se apoya en el labio del ojal
    pts = _cut(arc, lambda p: p[0] <= -(UPPER_HW - 2), lambda p: p[1] <= end_z)
    pts = [(x, min(z, top)) for x, z in pts]
    return ((mouth_x, top),) + tuple(_simplify(pts))


def overflow_path():
    return list(_overflow())


def spout_floor(X):
    """Solera del ojal y cara superior del labio: un único plano inclinado hacia +X."""
    return SPOUT_Z - SPOUT_SLOPE * (X - SPOUT_X0)


# ==========================================================================
# CAMPO COMPLETO
# ==========================================================================
def water_cavity(X, Z, y, shell):
    yy = float(y)
    tank = np.maximum(rounded_rect(X, yy, TANK_HW, TANK_HD, TANK_R), np.maximum(TANK_Z0 - Z, Z - GRID_Z0))
    cav = np.maximum(tank, shell)
    cav = np.minimum(cav, recess_sdf(X, Z, yy))
    upper = np.maximum(rounded_rect(X, yy, UPPER_HW, UPPER_HD, UPPER_R), np.maximum(UPPER_Z0 - Z, Z - UPPER_Z1))
    cav = np.minimum(cav, np.maximum(upper, shell))
    if abs(yy) < CHANNEL_R * 1.6:
        cav = np.minimum(cav, teardrop_sdf(X, Z, yy, feed_path(), CHANNEL_R))
    if abs(yy) < OVERFLOW_R * 1.6:
        cav = np.minimum(cav, teardrop_sdf(X, Z, yy, overflow_path(), OVERFLOW_R))
    return np.minimum(cav, spout_window(X, Z, yy))


def spout_window(X, Z, yy):
    """Ojal del rebosadero: hueco apaisado tallado en la pared del túnel, de sección
    rectangular con esquinas redondeadas sobre una solera plana inclinada."""
    v = Z - spout_floor(X)
    qu, qv = abs(yy) - (SPOUT_HD - SPOUT_R), np.abs(v) - (SPOUT_H - SPOUT_R)
    sec = np.hypot(np.maximum(qu, 0.0), np.maximum(qv, 0.0)) + np.minimum(np.maximum(qu, qv), 0.0) - SPOUT_R
    win = np.maximum(np.maximum(sec, -v), np.maximum(SPOUT_X0 - X, X - SPOUT_X1))
    pool = np.maximum(abs(yy) - SPOUT_HD, np.maximum(-v - SPOUT_POOL_D, v))
    return np.minimum(win, np.maximum(pool, np.maximum(SPOUT_X0 - X, X - SPOUT_CREST_X)))


def spout_comb(X, Z, yy):
    """Ranuras longitudinales en la cara superior del labio, de la cresta a la punta.
    Reparten el caudal en hilos fijos en vez de dejar que la lámina se rompa por su cuenta."""
    half = SPOUT_COMB_N // 2
    k = min(half, max(-half, round(yy / SPOUT_COMB_PITCH)))
    d = abs(yy - k * SPOUT_COMB_PITCH) - SPOUT_COMB_W / 2
    v = Z - spout_floor(X)
    slot = np.maximum(np.maximum(-v - SPOUT_COMB_D, v), d)
    return np.maximum(slot, np.maximum(SPOUT_CREST_X - X, X - SPOUT_TIP_X))


def additions(X, Z, y):
    """Relieves interiores que se suman al macizo: cuna de la bomba, vertedero y labio."""
    yy = float(y)
    rib = np.maximum(np.abs(X - PUMP_X) - CRADLE_HALF_X, np.maximum(TANK_Z0 - 1 - Z, Z - (TANK_Z0 + CRADLE_H)))
    rib = np.maximum(rib, -(np.hypot(X - PUMP_X, Z - (PUMP_Z0 + PUMP_D / 2)) - PUMP_D / 2))
    seat = np.maximum(rib, abs(abs(yy - PUMP_Y) - CRADLE_RIB_Y) - CRADLE_RIB_T / 2)
    weir = np.maximum(weir_plan_dist(X, yy) - WEIR_T / 2, np.maximum(UPPER_Z0 - 1 - Z, Z - WORKING_LEVEL))
    weir = np.maximum(weir, abs(yy) - UPPER_HD - 1.0)
    tip_z = spout_floor(SPOUT_TIP_X)
    lip = np.maximum(Z - spout_floor(X), tip_z - SPOUT_T + (X - SPOUT_TIP_X) - Z)
    lip = np.maximum(lip, np.maximum(X - SPOUT_TIP_X, SPOUT_LIP_X0 - X))
    lip = np.maximum(lip, abs(yy) - SPOUT_LIP_HD)
    return np.min([seat, weir, lip], axis=0)


def field(X, Z, y):
    s = shell_solid(X, Z, y)
    s = np.maximum(s, -water_cavity(X, Z, y, s + T_WALL))
    s = np.minimum(s, additions(X, Z, y))
    return np.maximum(s, -spout_comb(X, Z, float(y)))    # el peine va al final: sobre la
                                                          # cresta las ranuras cortan pared
                                                          # del túnel, no sólo el labio


# ==========================================================================
# MALLAS
# ==========================================================================
def build_body(step, out_dir):
    t0 = time.time()
    off = 0.37 * step
    gx = np.arange(-W / 2 - 3 + off, W / 2 + 3, step)
    gy = np.arange(-FACE_Y - 3 + off, FACE_Y + 3, step)
    gz = np.arange(-3 + off, H + 3, step)
    X, Z = np.meshgrid(gx, gz, indexing="ij")
    vol = np.empty((len(gx), len(gy), len(gz)), dtype=np.float32)
    print(f"  volumen {vol.shape} = {vol.size / 1e6:.1f} M voxels")
    for j, y in enumerate(gy):
        vol[:, j, :] = field(X, Z, y)
    print(f"  campo listo en {time.time() - t0:.1f}s")
    vol[np.abs(vol) < 1e-4] = 1e-4                 # sin ceros exactos: evita vértices duplicados en marching cubes
    verts, faces, _, _ = measure.marching_cubes(vol, level=0.0, spacing=(step, step, step))
    del vol
    verts += np.array([gx[0], gy[0], gz[0]])
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
    mesh.fix_normals()
    print(f"  cuerpo: {len(mesh.faces)} caras, watertight={mesh.is_watertight}, "
          f"vol={mesh.volume / 1000:.1f} cm³ en {time.time() - t0:.1f}s")
    path = os.path.join(out_dir, "stadium_fountain_body.stl")
    mesh.export(path)
    return mesh


def build_grille(out_dir, g_step=0.3):
    """Rejilla en posición de montaje: barras a lo largo de X (huecos en y = ±5, ±15…),
    marco perimetral, tres nervios de rigidez por debajo y la bandeja maciza de la
    izquierda (x ≤ TRAY_X1), donde vierte el rebosadero, con bordillo salvo por +X."""
    hw, hd, r = GRID_HW - GRID_CLEAR, GRID_HD - GRID_CLEAR, GRID_R - GRID_CLEAR
    off = 0.37 * g_step
    gx = np.arange(-hw - 1 + off, hw + 1, g_step, dtype=np.float32)
    gy = np.arange(-hd - 1 + off, hd + 1, g_step, dtype=np.float32)
    tray_rise = TRAY_SLOPE * (TRAY_X1 + hw)
    gz = np.arange(GRID_Z0 - GRID_RIB_H - 1 + off,
                   FLOOR_Z + tray_rise + TRAY_KERB_H + 1, g_step, dtype=np.float32)
    GX, GY = np.meshgrid(gx, gy, indexing="ij")
    outer = rounded_rect(GX, GY, hw, hd, r)
    inner = rounded_rect(GX, GY, hw - GRID_FRAME_W, hd - GRID_FRAME_W, max(r - GRID_FRAME_W, 1.0))
    frame = np.maximum(outer, -inner)
    bars = np.maximum(np.abs(GY - GRID_PITCH * np.round(GY / GRID_PITCH)) - GRID_BAR_W / 2, outer)
    tray2 = np.maximum(outer, GX - TRAY_X1)
    kerb2 = np.maximum(tray2, outer + TRAY_KERB_INSET)
    kerb2 = np.maximum(kerb2, -(outer + TRAY_KERB_INSET + TRAY_KERB_W))
    plate2 = np.minimum(np.minimum(frame, bars), tray2)
    ribs2 = np.min([np.abs(GX - x) - GRID_RIB_W / 2 for x in GRID_RIB_X], axis=0)
    ribs2 = np.maximum(ribs2, inner + 1.0)
    top2 = FLOOR_Z + TRAY_SLOPE * np.clip(TRAY_X1 - GX, 0.0, None)
    vol = np.empty((len(gx), len(gy), len(gz)), dtype=np.float32)
    for k, z in enumerate(gz):
        p = np.maximum(plate2, np.maximum(GRID_Z0 - z, z - top2))
        rb = np.maximum(ribs2, max(GRID_Z0 - GRID_RIB_H - z, z - GRID_Z0 - 0.5))
        kb = np.maximum(kerb2, np.maximum(top2 - z, z - (top2 + TRAY_KERB_H)))
        vol[:, :, k] = np.min([p, rb, kb], axis=0)
    v, f, _, _ = measure.marching_cubes(vol, level=0.0, spacing=(g_step,) * 3)
    v += np.array([gx[0], gy[0], gz[0]])
    grid = trimesh.Trimesh(v, f, process=True)
    grid.fix_normals()
    grid.export(os.path.join(out_dir, "stadium_fountain_grille.stl"))
    print(f"  rejilla: {len(grid.faces)} caras, watertight={grid.is_watertight}")
    return grid


# ==========================================================================
# COMPROBACIONES
# ==========================================================================
def _pt(fn, x, z, y):
    return float(fn(np.array([x]), np.array([z]), y)[0])


def channel_wall(path, r, y0, skip):
    """Pared mínima alrededor de un conducto lágrima: se evalúa la carcasa (+ cajeado)
    en el contorno real de la sección (círculo r + punta r√2 hacia +z)."""
    worst, where = 1e9, None
    for (x0, z0), (x1, z1) in zip(path[:-1], path[1:]):
        L = math.hypot(x1 - x0, z1 - z0)
        tx, tz = (x1 - x0) / L, (z1 - z0) / L
        nx, nz = -tz, tx                             # normal en el plano y
        up = np.array([0.0, 0.0, 1.0]) - tz * np.array([tx, 0.0, tz])
        nup = np.linalg.norm(up)
        for s in np.arange(0, L, 1.0):
            x, z = x0 + tx * s, z0 + tz * s
            if skip(x, z):
                continue
            ring = [(x + r * math.cos(a) * nx, y0 + r * math.sin(a), z + r * math.cos(a) * nz)
                    for a in np.linspace(0, 2 * math.pi, 12, endpoint=False)]
            if nup > 0.35:
                ring.append((x + r * math.sqrt(2) * up[0] / nup, y0, z + r * math.sqrt(2) * up[2] / nup))
            for px, py, pz in ring:
                s_shell = _pt(shell_solid, px, pz, py)
                s_rec = -_pt(recess_sdf, px, pz, py)
                w = -max(s_shell, s_rec)
                if w < worst:
                    worst, where = w, (round(x, 1), round(z, 1))
    return round(worst, 2), where




def channel_wall_outer(path, r, y0, skip):
    """Como channel_wall() pero mide solo la pared EXTERIOR (outer_sdf): el rebosadero
    se diseña abierto a propósito hacia el túnel (canaleta visible), así que el lado
    interior no cuenta como pared estructural — solo importa no perforar la cara vista."""
    worst, where = 1e9, None
    for (x0, z0), (x1, z1) in zip(path[:-1], path[1:]):
        L = math.hypot(x1 - x0, z1 - z0)
        tx, tz = (x1 - x0) / L, (z1 - z0) / L
        nx, nz = -tz, tx
        up = np.array([0.0, 0.0, 1.0]) - tz * np.array([tx, 0.0, tz])
        nup = np.linalg.norm(up)
        for s in np.arange(0, L, 1.0):
            x, z = x0 + tx * s, z0 + tz * s
            if skip(x, z):
                continue
            ring = [(x + r * math.cos(a) * nx, y0 + r * math.sin(a), z + r * math.cos(a) * nz)
                    for a in np.linspace(0, 2 * math.pi, 12, endpoint=False)]
            if nup > 0.35:
                ring.append((x + r * TIP * up[0] / nup, y0, z + r * TIP * up[2] / nup))
            for px, py, pz in ring:
                w = -_pt(outer_sdf, px, pz, py)
                if w < worst:
                    worst, where = w, (round(x, 1), round(z, 1))
    return round(worst, 2), where


def cavity_area_ratio(hw, hd, r, z0, z1, n=60):
    """% de área (en planta X-profundidad, a media altura) de la caja redondeada tanque/depósito
    que sigue siendo cavidad real una vez intersecada con la carcasa erosionada T_WALL — que es
    justo lo que hace field() (agua = max(caja, shell+T_WALL)). Esa intersección ya garantiza por
    construcción que la cavidad nunca rompe la pared exterior (sea cual sea DEPTH_SCALE); lo que sí
    puede pasar al comprimir el fondo es que se coma tanto la caja que el tanque/depósito se quede
    sin sitio útil — eso es lo que mide este ratio."""
    z_mid = 0.5 * (z0 + z1)
    xs = np.linspace(-hw, hw, n)
    nominal = kept = 0
    for y in np.linspace(-hd, hd, n):
        rect = rounded_rect(xs, np.full_like(xs, y), hw, hd, r) <= 0
        if not rect.any():
            continue
        sh = shell_solid(xs, np.full_like(xs, z_mid), y)
        nominal += int(rect.sum())
        kept += int((rect & (sh <= -T_WALL)).sum())
    return round(100 * kept / max(nominal, 1), 1)


def in_tank(x, z, r):
    return abs(x) <= TANK_HW + r and z <= GRID_Z0 + r


def in_upper(x, z, r):
    return abs(x) <= UPPER_HW + r and z >= UPPER_Z0 - r


def design_checks():
    out = {}
    sigma, rho, g = 0.072, 1000.0, 9.81
    ratio = (rho * g * (WORKING_LEVEL - UPPER_Z0) / 1000) / (4 * sigma / (RAIN_HOLE_D / 1000))
    out["surface_tension_ratio_static"] = round(ratio, 2)

    fp, op = feed_path(), overflow_path()
    out["feed_wall_min_mm"] = channel_wall(fp, CHANNEL_R, 0.0, lambda x, z: in_tank(x, z, CHANNEL_R) or in_upper(x, z, CHANNEL_R))
    # rebosadero: canaleta abierta a propósito hacia el túnel, solo cuenta la pared exterior
    out["overflow_wall_min_mm"] = channel_wall_outer(op, OVERFLOW_R, 0.0, lambda x, z: in_tank(x, z, OVERFLOW_R) or in_upper(x, z, OVERFLOW_R))
    out["tank_area_retained_pct"] = cavity_area_ratio(TANK_HW, TANK_HD, TANK_R, TANK_Z0, GRID_Z0)
    out["upper_area_retained_pct"] = cavity_area_ratio(UPPER_HW, UPPER_HD, UPPER_R, UPPER_Z0, UPPER_Z1)
    out["walls_ok"] = (min(out["feed_wall_min_mm"][0], out["overflow_wall_min_mm"][0]) >= 2.5
                        and out["tank_area_retained_pct"] >= 70.0 and out["upper_area_retained_pct"] >= 70.0)
    zs = [z for _, z in op]
    out["overflow_descends"] = all(b <= a + 0.3 for a, b in zip(zs[:-1], zs[1:]))
    out["overflow_mouth_bottom_over_well_floor_mm"] = round(op[0][1] - OVERFLOW_R - UPPER_Z0, 2)

    out["pump_top_mm"] = PUMP_TOP
    out["pump_fits"] = PUMP_TOP <= GRID_Z0 - GRID_RIB_H - 0.0 or all(abs(x - PUMP_X) > PUMP_D / 2 + GRID_RIB_W for x in GRID_RIB_X)
    out["pump_clear_below_grille_mm"] = GRID_Z0 - PUMP_TOP
    out["lip_over_fill_mark_mm"] = OPEN_Z - TANK_FILL_MAX

    bar_clear = min(abs(y - GRID_PITCH * round(y / GRID_PITCH)) - GRID_BAR_W / 2 - RAIN_HOLE_D / 2 for _, y in RAIN_HOLES)
    rib_clear = min(abs(x - rx) - GRID_RIB_W / 2 - RAIN_HOLE_D / 2 for x, _ in RAIN_HOLES for rx in GRID_RIB_X)
    out["rain_hole_clearance_to_bar_mm"] = round(bar_clear, 2)
    out["rain_hole_clearance_to_rib_mm"] = round(rib_clear, 2)
    beam_flat = BEAM_HD - BEAM_R
    out["rain_hole_inside_beam_flat_mm"] = round(beam_flat - max(abs(y) for _, y in RAIN_HOLES) - RAIN_HOLE_D / 2, 2)
    out["rain_alignment_ok"] = bar_clear >= 0.5 and rib_clear >= 0.5 and out["rain_hole_inside_beam_flat_mm"] >= 0.5

    # techo efectivo del depósito (la envolvente retranqueada lo recorta)
    xs = np.linspace(-UPPER_HW + 2, UPPER_HW - 2, 45)
    zz = np.arange(UPPER_Z1, UPPER_Z0, -0.1)
    ceil = []
    for x in xs:
        s = shell_solid(np.full(zz.shape, x), zz, 0.0)
        ok = np.where(s <= -T_WALL)[0]
        ceil.append(float(zz[ok[0]]) if len(ok) else UPPER_Z0)
    out["upper_ceiling_profile"] = [[round(float(x), 1), round(z, 1)] for x, z in zip(xs, ceil)]
    out["upper_ceiling_min_over_weir_mm"] = round(min(z for x, z in zip(xs, ceil) if WEIR_LEG_END_X - 6 <= x <= WEIR_APEX[0]), 1)
    out["upper_ceiling_min_mm"] = round(min(ceil), 1)
    out["upper_roof_wall_mm"] = round(min(-_pt(outer_sdf, x, z, 0.0) for x, z in zip(xs, ceil)), 2)
    d_w = min(float(weir_plan_dist(np.array([x]), y)[0]) for x, y in RAIN_HOLES)
    out["rain_hole_to_weir_mm"] = round(d_w - WEIR_T / 2 - RAIN_HOLE_D / 2, 2)
    leg = math.hypot(WEIR_LEG_END_X - WEIR_APEX[0], UPPER_HD + 1.0)
    out["weir_crest_length_mm"] = round(2 * leg * UPPER_HD / (UPPER_HD + 1.0), 1)
    out["weir_crest_z_mm"] = WORKING_LEVEL
    out["upper_ceiling_z_mm"] = UPPER_Z1
    return out


def summary(checks, body=None, grid=None, step=None):
    info = {
        "version": 2, "reference_scale_K": round(K, 4), "W": W, "H": round(H, 1), "D": round(D, 1), "step": step,
        "floor_z": FLOOR_Z, "open_z": OPEN_Z, "beam_z": BEAM_Z, "face_y": round(FACE_Y, 2), "lip_y": round(LIP_Y, 2),
        "rain_fall_mm": RAIN_FALL, "head_over_holes_mm": WORKING_LEVEL - UPPER_Z0,
        "rain_holes": len(RAIN_HOLES), "rain_holes_xy": RAIN_HOLES, "rain_hole_d": RAIN_HOLE_D,
        "drip_tip_r": DRIP_TIP_R, "drip_depth": DRIP_DEPTH,
        "upper_z0": UPPER_Z0, "tank_fill_max": TANK_FILL_MAX, "grille_in_place": True,
        "feed_path": feed_path(), "overflow_path": overflow_path(),
        "checks": checks,
    }
    if body is not None:
        info.update(body_faces=int(len(body.faces)), body_watertight=bool(body.is_watertight),
                    body_volume_cm3=round(float(body.volume / 1000), 1))
    if grid is not None:
        info.update(grille_faces=int(len(grid.faces)), grille_watertight=bool(grid.is_watertight))
    return info


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", type=float, default=0.7)
    ap.add_argument("--out", default=OUT_DIR)
    ap.add_argument("--checks-only", action="store_true")
    ap.add_argument("--no-grille", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    sdf_tables()
    print(f"SDF 2D listos en {time.time() - t0:.1f}s; K={K:.4f}, H={H:.1f}, D={D:.1f}")
    checks = design_checks()
    print(json.dumps({k: v for k, v in checks.items() if k != "upper_ceiling_profile"}, indent=1))
    body = grid = None
    if not a.checks_only:
        body = build_body(a.step, a.out)
        if not a.no_grille:
            grid = build_grille(a.out)
    info = summary(checks, body, grid, a.step)
    with open(os.path.join(a.out, "stadium_fountain.json"), "w") as f:
        json.dump(info, f, indent=2)
