"""
Análisis hidráulico de la consola-fuente con una bomba de 95 L/h.

    python3 hydraulics.py [--q0 95] [--hmax 0.8] [--mesh output/stadium_fountain_body_final.stl]

Mide las áreas reales (tanque, depósito, pozo) sobre la malla final y resuelve el
punto de funcionamiento bomba ↔ depósito con tres modelos de lluvia, siguiendo los
criterios de WORMHOLE (src/checks.py):

  T  Torricelli, Cd 0,62 ............ cota SUPERIOR del caudal de lluvia
  C  Torricelli con contrapresión capilar del chorro (2σ/d) ... estimación central
  D  goteo de Tate a 3 gotas/s ...... cota INFERIOR (régimen real en WORMHOLE)

La curva de la bomba no viene en la ficha más que como caudal libre: se modela
lineal Q = Q0·(1 − H/Hmax) y se barre Hmax (0,5 / 0,8 / 1,1 m, rango típico de las
bombas sumergibles USB de 80–120 L/h).

Salida: output/hidraulica_95Lh.json y output/hidraulica_95Lh.md
"""
from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import dataclass, asdict

import numpy as np
import trimesh

import importlib

# Generador a analizar: FOUNTAIN_MODULE=build_stadium_fountain_v2 python3 hydraulics.py
B = importlib.import_module(os.environ.get("FOUNTAIN_MODULE", "build_stadium_fountain_v2"))

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = getattr(B, "OUT_DIR", os.path.join(HERE, "output"))

RHO, G, SIGMA, NU = 1000.0, 9.81, 0.072, 1.0e-6      # agua a 20 °C (SI)
CD_ORIFICE = 0.62                                   # igual que WORMHOLE
DRIPS_PER_S = 3.0                                   # igual que WORMHOLE
CD_WEIR = 1.84                                      # vertedero de pared delgada (SI)
CHEVRON_EFF = 0.85                                  # la cresta oblicua rinde menos que su longitud
FDM_ROUGHNESS = 1.5                                 # factor de fricción del canal impreso
TUBE_ID, TUBE_L = 6.0, 60.0                         # silicona bomba → boca del canal (mm)
HMAX_SWEEP = (0.5, 0.8, 1.1)                        # m
AIR_GAP_MIN = 1.5                                   # mm entre lámina y techo (ventilación)
PUMP_SUBMERGE_MIN = 2.0                             # mm de agua sobre la bomba
FILL_MARK = B.TANK_FILL_MAX                         # marca de llenado con la bomba PARADA


# --------------------------------------------------------------------------- geometría medida
def teardrop_area_perimeter(r: float) -> tuple[float, float]:
    """Sección lágrima: círculo r + punta a 45° (dos tangentes de longitud r)."""
    area = math.pi * r * r + r * r * (1 - math.pi / 4)
    perim = 1.5 * math.pi * r + 2 * r
    return area, perim


def path_length(path) -> float:
    return sum(math.dist(a, b) for a, b in zip(path[:-1], path[1:]))


def path_bend_k(path) -> float:
    """Suma de pérdidas singulares en los quiebros de la polilínea (codo a inglete)."""
    k = 0.0
    for a, b, c in zip(path[:-2], path[1:-1], path[2:]):
        u = np.subtract(b, a); v = np.subtract(c, b)
        cosang = float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)))
        k += 1.1 * (1 - max(-1.0, min(1.0, cosang)))
    return k


def cavity_areas(mesh: trimesh.Trimesh, z: float) -> list[tuple[float, float, float]]:
    """Huecos interiores de la sección horizontal a cota z: (área mm², cx, cy)."""
    sec = mesh.section(plane_origin=(0, 0, z), plane_normal=(0, 0, 1))
    if sec is None:
        return []
    planar, to3d = sec.to_2D()
    holes = []
    for poly in planar.polygons_full:
        for ring in poly.interiors:
            from shapely.geometry import Polygon
            p = Polygon(ring)
            c = to3d @ np.array([p.centroid.x, p.centroid.y, 0.0, 1.0])
            holes.append((p.area, float(c[0]), float(c[1])))
    return holes


@dataclass(frozen=True)
class Geometry:
    tank_area: float            # mm² de lámina libre en el tanque (z 32–38)
    res_area: float             # mm² del depósito principal (lado orificios)
    well_area: float            # mm² del pozo del vertedero
    feed_len: float
    feed_area: float
    feed_dh: float
    feed_k_bends: float
    over_len: float
    over_area: float
    ceiling_over_weir: float    # z del techo efectivo sobre el tabique


def measure(mesh_path: str, checks: dict) -> Geometry:
    mesh = trimesh.load(mesh_path)
    tank = []
    for z in getattr(B, "TANK_AREA_Z", (32.0, 35.0, 38.0)):
        hs = [h for h in cavity_areas(mesh, z)
              if abs(h[2]) < B.TANK_HD + 2 and abs(h[1]) < getattr(B, "TANK_HW", 1e9) + 2]
        tank.append(sum(a for a, _, _ in hs))
    zr = (B.UPPER_Z0 + B.WORKING_LEVEL) / 2
    hs = [h for h in cavity_areas(mesh, zr) if abs(h[2]) < B.UPPER_HD + 2 and h[0] > 50]
    main = sum(a for a, cx, _ in hs if cx > B.WEIR_APEX[0] - 6)
    well = sum(a for a, cx, _ in hs if cx <= B.WEIR_APEX[0] - 6)
    fa, fp = teardrop_area_perimeter(B.CHANNEL_R)
    oa, _ = teardrop_area_perimeter(B.OVERFLOW_R)
    feed = B.feed_path()
    return Geometry(
        tank_area=float(np.mean(tank)), res_area=main, well_area=well,
        feed_len=path_length(feed), feed_area=fa, feed_dh=4 * fa / fp, feed_k_bends=path_bend_k(feed),
        over_len=path_length(B.overflow_path()), over_area=oa,
        ceiling_over_weir=checks["upper_ceiling_min_over_weir_mm"],
    )


# --------------------------------------------------------------------------- modelos
def friction(re: float) -> float:
    if re < 2300:
        return 64 / max(re, 1e-9)
    return max(0.316 / re ** 0.25, 64 / re)           # Blasius (transición conservadora)


def feed_losses_m(q_m3s: float, geo: Geometry) -> float:
    """Pérdidas tubo + canal impreso + singulares, en m de columna."""
    a_t = math.pi * (TUBE_ID / 2000) ** 2
    v_t = q_m3s / a_t
    re_t = v_t * TUBE_ID / 1000 / NU
    a_c = geo.feed_area * 1e-6
    v_c = q_m3s / a_c
    re_c = v_c * geo.feed_dh / 1000 / NU
    hv_t, hv_c = v_t ** 2 / (2 * G), v_c ** 2 / (2 * G)
    major = friction(re_t) * TUBE_L / TUBE_ID * hv_t + FDM_ROUGHNESS * friction(re_c) * geo.feed_len / geo.feed_dh * hv_c
    k_expansion = (1 - a_t / a_c) ** 2
    minor = 0.5 * hv_t + k_expansion * hv_t + geo.feed_k_bends * hv_c + 1.0 * hv_c   # boca, ensanche, codos, salida
    return major + minor


def pump_flow(static_m: float, q0_m3s: float, hmax: float, geo: Geometry) -> float:
    """Q que cumple Q = Q0·(1 − (Hest + pérdidas(Q))/Hmax); 0 si no llega."""
    lo, hi = 0.0, q0_m3s
    if static_m >= hmax:
        return 0.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if mid - q0_m3s * (1 - (static_m + feed_losses_m(mid, geo)) / hmax) > 0:
            hi = mid
        else:
            lo = mid
    return lo


H_RETAIN = 4 * SIGMA / (RHO * G * B.RAIN_HOLE_D / 1000)     # m: menisco que hay que vencer al arrancar
H_JET = 2 * SIGMA / (RHO * G * B.RAIN_HOLE_D / 1000)        # m: contrapresión del chorro ya formado
A_HOLE = math.pi * (B.RAIN_HOLE_D / 2000) ** 2
V_TATE = math.pi * B.RAIN_HOLE_D / 1000 * SIGMA / (RHO * G)  # m³ por gota
N_HOLES = len(B.RAIN_HOLES)


def rain_flow(h_m: float, model: str) -> float:
    """Caudal total de lluvia (m³/s) con columna h sobre el suelo del depósito, orificios ya cebados."""
    if model == "T":
        return N_HOLES * CD_ORIFICE * A_HOLE * math.sqrt(2 * G * max(h_m, 0))
    if model == "C":
        return N_HOLES * CD_ORIFICE * A_HOLE * math.sqrt(2 * G * max(h_m - H_JET, 0))
    return N_HOLES * V_TATE * DRIPS_PER_S if h_m > H_JET else 0.0


def weir_flow(h_over_m: float, geo_len_mm: float) -> float:
    return CD_WEIR * CHEVRON_EFF * geo_len_mm / 1000 * max(h_over_m, 0) ** 1.5


def weir_head(q_m3s: float, geo_len_mm: float) -> float:
    return (max(q_m3s, 0) / (CD_WEIR * CHEVRON_EFF * geo_len_mm / 1000)) ** (2 / 3)


@dataclass(frozen=True)
class OperatingPoint:
    model: str
    hmax_m: float
    level_mm: float             # z de la lámina en el depósito
    head_over_holes_mm: float
    tank_level_mm: float
    pump_lh: float
    rain_lh: float
    overflow_lh: float
    total_head_mm: float
    feed_loss_mm: float
    air_gap_mm: float
    pump_cover_mm: float
    retention_ratio: float
    status: str


def solve(model: str, hmax: float, q0_m3s: float, geo: Geometry, crest_len: float) -> OperatingPoint:
    v_channels = geo.feed_area * geo.feed_len + math.pi * (TUBE_ID / 2) ** 2 * TUBE_L   # mm³ siempre llenos en marcha

    def state(level_mm: float):
        h = (level_mm - B.UPPER_Z0) / 1000
        q_rain = rain_flow(h, model)
        q_weir = weir_flow(h - (B.WORKING_LEVEL - B.UPPER_Z0) / 1000, crest_len)
        v_up = geo.res_area * (level_mm - B.UPPER_Z0) + v_channels
        tank = FILL_MARK - v_up / geo.tank_area
        static = (level_mm - tank) / 1000
        q_pump = pump_flow(static, q0_m3s, hmax, geo)
        return q_pump, q_rain, q_weir, tank, static

    lo, hi = B.UPPER_Z0 + H_JET * 1000 + 0.01, geo.ceiling_over_weir
    if state(hi)[0] > sum(state(hi)[1:3]):
        level = hi
    elif state(lo)[0] < sum(state(lo)[1:3]):
        level = lo
    else:
        for _ in range(60):
            mid = (lo + hi) / 2
            qp, qr, qw, _, _ = state(mid)
            lo, hi = (mid, hi) if qp > qr + qw else (lo, mid)
        level = (lo + hi) / 2
    qp, qr, qw, tank, static = state(level)
    qr = min(qr, qp)
    qw = max(qp - qr, 0.0)
    h_mm = level - B.UPPER_Z0
    loss = feed_losses_m(qp, geo) * 1000
    air = geo.ceiling_over_weir - level
    cover = tank - B.PUMP_TOP
    ratio = (h_mm / 1000) / H_RETAIN
    problems = []
    if ratio < 1.3:
        problems.append("columna < 1,3× retención: goteo irregular")
    if air < AIR_GAP_MIN:
        problems.append("lámina toca el techo: se tapona la ventilación")
    if cover < PUMP_SUBMERGE_MIN:
        problems.append("bomba poco sumergida")
    if qp <= 0:
        problems.append("la bomba no llega a la altura")
    lh = 3.6e6
    return OperatingPoint(model, hmax, round(level, 1), round(h_mm, 1), round(tank, 1), round(qp * lh, 1),
                          round(qr * lh, 1), round(qw * lh, 1), round(static * 1000 + loss, 1), round(loss, 1),
                          round(air, 1), round(cover, 1), round(ratio, 2), "OK" if not problems else "; ".join(problems))


# --------------------------------------------------------------------------- informe
def analyse(q0_lh: float, mesh_path: str) -> dict:
    info = json.load(open(os.path.join(OUT, "stadium_fountain.json")))
    checks = info["checks"]
    geo = measure(mesh_path, checks)
    crest = checks["weir_crest_length_mm"]
    q0 = q0_lh / 3.6e6
    points = [solve(m, hm, q0, geo, crest) for m in ("T", "C", "D") for hm in HMAX_SWEEP]

    # rebosadero: boca lateral del canal en el pozo (lámina libre ≈ vertedero de ancho 0,8·2r)
    b_mouth = 0.8 * 2 * B.OVERFLOW_R / 1000
    h_mouth = (2 * B.OVERFLOW_R + B.OVERFLOW_R * (math.sqrt(2) - 1)) / 1000
    q_free = CD_WEIR * b_mouth * h_mouth ** 1.5
    well_depth_max = (B.WORKING_LEVEL - 2 - B.UPPER_Z0) / 1000
    q_orifice = CD_ORIFICE * geo.over_area * 1e-6 * math.sqrt(2 * G * (well_depth_max - B.OVERFLOW_R / 1000))
    worst_surplus = max(p.overflow_lh for p in points) / 3.6e6

    # chorro: velocidad, Weber, longitud de rotura (Grant & Middleman) y llegada a la rejilla
    central = next(p for p in points if p.model == "C" and p.hmax_m == 0.8)
    v_jet = math.sqrt(2 * G * max(central.head_over_holes_mm / 1000 - H_JET, 0))
    d = B.RAIN_HOLE_D / 1000
    we = RHO * v_jet ** 2 * d / SIGMA
    oh = 1.0e-3 / math.sqrt(RHO * SIGMA * d)
    l_break = d * 19.5 * (math.sqrt(we) * (1 + 3 * oh)) ** 0.85 * 1000
    fall = B.RAIN_FALL / 1000
    v_impact = math.sqrt(v_jet ** 2 + 2 * G * fall)

    # arranque y parada
    v_ret = geo.res_area * H_RETAIN * 1000                       # mm³ que quedan colgados por el menisco
    v_run = geo.res_area * (central.level_mm - B.UPPER_Z0)
    v_ch = geo.feed_area * geo.feed_len + math.pi * (TUBE_ID / 2) ** 2 * TUBE_L
    t_prime = (v_ret + v_ch) / (central.pump_lh / 3.6e6 * 1e9)
    rise_if_topped_running = (v_run - v_ret + v_ch) / geo.tank_area
    tank_total_l = geo.tank_area * (FILL_MARK - B.TANK_Z0) / 1e6

    return {
        "pump": {"q0_lh": q0_lh, "hmax_sweep_m": HMAX_SWEEP, "curve": "lineal Q=Q0(1-H/Hmax)"},
        "geometry_measured": asdict(geo),
        "holes": {"n": N_HOLES, "d_mm": B.RAIN_HOLE_D, "retention_head_mm": round(H_RETAIN * 1000, 1),
                  "jet_backpressure_mm": round(H_JET * 1000, 1), "tate_drop_mm3": round(V_TATE * 1e9, 1),
                  "static_crest_ratio": round((B.WORKING_LEVEL - B.UPPER_Z0) / 1000 / H_RETAIN, 2)},
        "operating_points": [asdict(p) for p in points],
        "overflow": {"crest_len_mm": crest, "crest_z": B.WORKING_LEVEL,
                     "weir_head_at_q0_mm": round(weir_head(q0, crest) * 1000, 1),
                     "worst_surplus_lh": round(worst_surplus * 3.6e6, 1),
                     "mouth_free_surface_capacity_lh": round(q_free * 3.6e6, 1),
                     "mouth_orifice_capacity_lh": round(q_orifice * 3.6e6, 1),
                     "vents_while_running": worst_surplus <= q_free,
                     "never_drowns_weir": q0 <= q_orifice},
        "jet": {"v_exit_ms": round(v_jet, 2), "weber": round(we, 1), "breakup_len_mm": round(l_break, 0),
                "fall_mm": B.RAIN_FALL, "impact_ms": round(v_impact, 2),
                "regime": "chorro que rompe en gotas antes de la rejilla" if we > 4 and l_break < B.RAIN_FALL
                else ("chorro continuo hasta la rejilla" if we > 4 else "goteo")},
        "startup_shutdown": {"prime_time_s": round(t_prime, 1), "tank_water_l": round(tank_total_l, 2),
                             "retained_after_stop_cm3": round(v_ret / 1000, 1),
                             "tank_rise_if_topped_up_running_mm": round(rise_if_topped_running, 1),
                             "fill_mark_z": FILL_MARK, "lip_z": B.OPEN_Z},
    }


def report_md(r: dict) -> str:
    g = r["geometry_measured"]; h = r["holes"]; o = r["overflow"]; j = r["jet"]; s = r["startup_shutdown"]
    names = {"T": "Torricelli (máx.)", "C": "capilar (central)", "D": "goteo Tate (mín.)"}
    lines = [
        f"# Hidráulica con bomba de {r['pump']['q0_lh']:.0f} L/h",
        "",
        "## Geometría medida sobre la malla final",
        f"- Lámina libre del tanque: {g['tank_area']:.0f} mm²; depósito {g['res_area']:.0f} mm²; pozo {g['well_area']:.0f} mm².",
        f"- Canal de alimentación: {g['feed_len']:.0f} mm, sección lágrima {g['feed_area']:.1f} mm², Dh {g['feed_dh']:.1f} mm.",
        f"- Techo efectivo sobre el vertedero: z {g['ceiling_over_weir']:.1f}; cresta z {o['crest_z']:.0f}, longitud {o['crest_len_mm']:.1f} mm.",
        f"- {h['n']} orificios Ø{h['d_mm']} mm. El menisco retiene {h['retention_head_mm']} mm de columna; la cresta da {h['static_crest_ratio']}× eso en parado.",
        "",
        "## Punto de funcionamiento",
        "",
        "| Lluvia | Hmax m | Nivel z | Columna mm | Tanque z | Bomba L/h | Lluvia L/h | Rebose L/h | Altura mm | Aire mm | Bomba cubierta mm | Estado |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for p in r["operating_points"]:
        lines.append(f"| {names[p['model']]} | {p['hmax_m']} | {p['level_mm']} | {p['head_over_holes_mm']} | {p['tank_level_mm']} | "
                     f"{p['pump_lh']} | {p['rain_lh']} | {p['overflow_lh']} | {p['total_head_mm']} | {p['air_gap_mm']} | "
                     f"{p['pump_cover_mm']} | {p['status']} |")
    lines += [
        "",
        "## Rebosadero",
        f"- Peor excedente a evacuar: {o['worst_surplus_lh']} L/h. La boca del canal lo traga en lámina libre hasta {o['mouth_free_surface_capacity_lh']} L/h.",
        f"- Ahogada, la boca admite {o['mouth_orifice_capacity_lh']} L/h antes de que el pozo alcance la cresta.",
        f"- Si toda la bomba fuera al rebose, la lámina sobre la cresta sería de {o['weir_head_at_q0_mm']} mm.",
        "",
        "## Lluvia",
        f"- Salida a {j['v_exit_ms']} m/s, Weber {j['weber']}, rotura a unos {j['breakup_len_mm']:.0f} mm; caída {j['fall_mm']:.0f} mm, impacto {j['impact_ms']} m/s.",
        f"- Régimen: {j['regime']}.",
        "",
        "## Arranque y parada",
        f"- Cebado del depósito en {s['prime_time_s']} s. Agua en el tanque hasta la marca: {s['tank_water_l']} L.",
        f"- Al parar quedan colgados {s['retained_after_stop_cm3']} cm³ en el depósito.",
        f"- Rellenar CON LA BOMBA PARADA hasta z {s['fill_mark_z']}. Si se rellena en marcha, al parar sube {s['tank_rise_if_topped_up_running_mm']} mm y el labio del marco está en z {s['lip_z']}.",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--q0", type=float, default=95.0)
    ap.add_argument("--mesh", default=os.path.join(OUT, "stadium_fountain_body_final.stl"))
    a = ap.parse_args()
    res = analyse(a.q0, a.mesh)
    with open(os.path.join(OUT, "hidraulica_95Lh.json"), "w") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    md = report_md(res)
    with open(os.path.join(OUT, "hidraulica_95Lh.md"), "w") as f:
        f.write(md)
    print(md)
