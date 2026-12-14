#!/usr/bin/env python3
"""
Consola/banco "stadium" con túnel — generador paramétrico por campo implícito.

Sin fal.ai ni malla de partida: toda la geometría sale de una función de
distancia (SDF) construida según la descripción de la pieza:

  1. Silueta stadium alargada con esquinas CÓNICAS (Bézier racional, rho
     distinto arriba/abajo) y crown (abombado) en tapa y laterales.
  2. Perfil en profundidad abombado ("cintura" detrás del centro, caída
     asimétrica: larga hacia delante, corta hacia atrás).
  3. Rollover frontal de RADIO VARIABLE (tapa / esquina / lateral / base)
     → banda frontal plana → fillet pequeño constante → túnel.
  4. Hueco con radios de esquina menores que los exteriores (no concéntrico).
  5. Túnel con draft hacia atrás, paredes levemente cóncavas, radio de
     esquina distinto al del hueco frontal (doble línea), suelo rebajado
     con lamas longitudinales.
  6. Cuatro patas circulares retranqueadas.

Uso:
    python3 build_stadium.py                  # resolución de trabajo (0.5 mm)
    python3 build_stadium.py --step 0.35      # resolución final
    python3 build_stadium.py --scale 2.0      # H = 200 mm en vez de 100

Salida: output/stadium_console.stl (+ stadium_console.json con métricas)
"""

import argparse
import json
import math
import os
import time

import numpy as np
from scipy.ndimage import map_coordinates
from skimage import measure
import trimesh

# ---------------------------------------------------------------------------
# PARÁMETROS (todo en mm, referidos a H = 100 mm; --scale multiplica todo)
# ---------------------------------------------------------------------------
H = 100.0                    # alto exterior
W = 2.10 * H                 # ancho exterior  (≈ 2,1 × alto)
D = 0.47 * H                 # profundidad     (≈ 0,45–0,5 × alto)

R_CORNER_OUT = 0.38 * H      # radio "nominal" de esquina exterior (35–40 % H)
RHO_TOP = 0.55               # conicidad esquinas superiores (0.414 = círculo)
RHO_BOTTOM = 0.62            # inferiores: cierran más rápido hacia el vértice
CROWN_TOP = 1.5              # bombeo de tapa/base (sagita, mm)
CROWN_SIDE = 0.9             # abombado de laterales (sagita, mm)

# Perfil en profundidad ("almohada"): escala de la sección según y.
WAIST_Y = -0.10 * D          # cintura (sección máxima) ligeramente detrás del centro (y=+ es frontal)
DROP_FRONT = 1.6             # caída de la sección al llegar al frontal (mm sobre H/2)
DROP_BACK = 1.1              # caída hacia la trasera (más corta → parece más recta)

# Rollover frontal de radio variable (mm)
R_ROLL_TOP = 8.5
R_ROLL_SIDE = 6.5
R_ROLL_CORNER = 10.5
R_ROLL_BOTTOM = 7.0
ROLL_BACK_FACTOR = 0.55      # el rollover trasero es más apretado

# Hueco frontal (radios claramente menores que los exteriores)
T_TOP = 12.5                 # pared superior/inferior en el tramo recto
T_SIDE = 14.0                # pared lateral
R_CORNER_IN = 0.15 * H       # radio de esquina del hueco frontal
FILLET_IN = 1.5              # fillet banda → túnel (pequeño y constante)
T_LIP = 3.5                  # profundidad del labio frontal antes del túnel

# Túnel
R_CORNER_TUNNEL = 0.19 * H   # radio de esquina del túnel (≠ hueco → doble línea)
DRAFT_DEG = 1.5              # estrechamiento hacia atrás
CONCAVE = 0.6                # abombado cóncavo de las paredes del túnel (mm)
FLOOR_STEP = 2.5             # suelo rebajado respecto al borde frontal
SLAT_PITCH = 8.0             # paso de las lamas
SLAT_HEIGHT = 1.6            # altura de las lamas

# Patas
FOOT_R = 5.5
FOOT_H = 3.0
FOOT_X = 0.32 * W            # retranqueo: ±FOOT_X, ±FOOT_Y
FOOT_Y = 0.28 * D
FOOT_EMBED = 2.0             # cuánto entra la pata en el cuerpo (unión limpia)

# ---------------------------------------------------------------------------


def conic_corner(p0, p1, p2, rho, n=40):
    """Bézier cuadrática racional (cónica). rho=0.414 → arco circular,
    mayor rho → entra suave y 'acelera' hacia el vértice."""
    w = rho / (1.0 - rho)
    t = np.linspace(0.0, 1.0, n, endpoint=False)[:, None]
    b0, b1, b2 = (1 - t) ** 2, 2 * w * t * (1 - t), t ** 2
    den = b0 + b1 + b2
    return (b0 * p0 + b1 * p1 + b2 * p2) / den


def outer_profile(w, h, rc, rho_top, rho_bot, crown_top, crown_side, n_side=120, n_corner=60):
    """Polilínea cerrada CCW (x, z) del contorno exterior en el plano frontal."""
    hw, hh = w / 2, h / 2
    pts = []
    def seg(a, b, n):
        t = np.linspace(0, 1, n, endpoint=False)[:, None]
        return np.asarray(a) * (1 - t) + np.asarray(b) * t
    # lateral derecho (de abajo a arriba)
    pts.append(seg((hw, -(hh - rc)), (hw, hh - rc), n_side // 2))
    pts.append(conic_corner(np.array([hw, hh - rc]), np.array([hw, hh]), np.array([hw - rc, hh]), rho_top, n_corner))
    pts.append(seg((hw - rc, hh), (-(hw - rc), hh), n_side))
    pts.append(conic_corner(np.array([-(hw - rc), hh]), np.array([-hw, hh]), np.array([-hw, hh - rc]), rho_top, n_corner))
    pts.append(seg((-hw, hh - rc), (-hw, -(hh - rc)), n_side // 2))
    pts.append(conic_corner(np.array([-hw, -(hh - rc)]), np.array([-hw, -hh]), np.array([-(hw - rc), -hh]), rho_bot, n_corner))
    pts.append(seg((-(hw - rc), -hh), (hw - rc, -hh), n_side))
    pts.append(conic_corner(np.array([hw - rc, -hh]), np.array([hw, -hh]), np.array([hw, -(hh - rc)]), rho_bot, n_corner))
    p = np.vstack(pts)
    # Crown: ninguna cara plana. Desplazamiento concentrado en el centro de
    # cada tramo, nulo en las esquinas → mantiene la continuidad de curvatura.
    x, z = p[:, 0].copy(), p[:, 1].copy()
    fx = (1 - np.clip(np.abs(x) / hw, 0, 1) ** 2) ** 2
    fz = (1 - np.clip(np.abs(z) / hh, 0, 1) ** 2) ** 2
    p[:, 0] = x * (1 + crown_side / hw * fz)
    p[:, 1] = z * (1 + crown_top / hh * fx)
    return p


def polyline_sdf(poly, gx, gz, chunk=15000):
    """SDF 2D (negativo dentro) de una polilínea cerrada sobre la malla (gx, gz)."""
    X, Z = np.meshgrid(gx, gz, indexing="ij")
    P = np.stack([X.ravel(), Z.ravel()], axis=1).astype(np.float64)
    A = poly
    B = np.roll(poly, -1, axis=0)
    AB = B - A
    ab2 = np.maximum((AB ** 2).sum(1), 1e-12)
    dist = np.empty(len(P))
    for s in range(0, len(P), chunk):
        p = P[s:s + chunk]
        ap = p[:, None, :] - A[None, :, :]
        t = np.clip((ap * AB[None]).sum(2) / ab2[None], 0, 1)
        proj = A[None] + t[..., None] * AB[None]
        d2 = ((p[:, None, :] - proj) ** 2).sum(2)
        dist[s:s + chunk] = np.sqrt(d2.min(1))
    # test interior por paridad de cruces (rayo +x)
    inside = np.zeros(len(P), dtype=bool)
    for i in range(len(A)):
        (x1, z1), (x2, z2) = A[i], B[i]
        cond = (z1 > P[:, 1]) != (z2 > P[:, 1])
        with np.errstate(divide="ignore", invalid="ignore"):
            xint = x1 + (P[:, 1] - z1) * (x2 - x1) / (z2 - z1)
        inside ^= cond & (P[:, 0] < xint)
    sdf = np.where(inside, -dist, dist)
    return sdf.reshape(X.shape)


def rounded_rect(x, z, hw, hh, r):
    qx = np.abs(x) - (hw - r)
    qz = np.abs(z) - (hh - r)
    return (np.sqrt(np.maximum(qx, 0) ** 2 + np.maximum(qz, 0) ** 2)
            + np.minimum(np.maximum(qx, qz), 0) - r)


def rounded_intersection(a, b, r):
    """Intersección de dos SDF con la arista convexa redondeada de radio r."""
    a1, b1 = a + r, b + r
    return (np.minimum(np.maximum(a1, b1), 0)
            + np.sqrt(np.maximum(a1, 0) ** 2 + np.maximum(b1, 0) ** 2) - r)


def build(step, scale, out_dir):
    t0 = time.time()
    S = scale
    h, w, d = H * S, W * S, D * S
    yf, yb = d / 2, -d / 2

    # ---- perfil exterior 2D y su SDF en malla fina ----------------------
    poly = outer_profile(w, h, R_CORNER_OUT * S, RHO_TOP, RHO_BOTTOM, CROWN_TOP * S, CROWN_SIDE * S)
    fine = step / 2
    pad = 6 * S
    gx2 = np.arange(-w / 2 - pad, w / 2 + pad + fine, fine)
    gz2 = np.arange(-h / 2 - pad, h / 2 + pad + fine, fine)
    sdf2 = polyline_sdf(poly, gx2, gz2)
    print(f"  SDF 2D {sdf2.shape} en {time.time() - t0:.1f}s")

    # ---- malla 3D --------------------------------------------------------
    foot_bottom = -h / 2 - CROWN_TOP * S - FOOT_H * S
    # Desfase de una fracción de voxel: si un plano de corte (y = yf, y = yb,
    # z = suelo de las patas) cae EXACTAMENTE sobre una fila de muestras, marching
    # cubes genera triángulos degenerados y la malla deja de ser estanca.
    off = 0.37 * step
    gx = np.arange(-w / 2 - 3 * S + off, w / 2 + 3 * S, step)
    gy = np.arange(yb - 3 * S + off, yf + 3 * S, step)
    gz = np.arange(foot_bottom - 2 * S + off, h / 2 + CROWN_TOP * S + 3 * S, step)
    X, Z = np.meshgrid(gx, gz, indexing="ij")
    vol = np.empty((len(gx), len(gy), len(gz)), dtype=np.float32)
    print(f"  volumen {vol.shape} = {vol.size / 1e6:.1f} M voxels")

    # ángulo normalizado alrededor del perfil → radio de rollover variable
    phi = np.arctan2(Z / (h / 2), X / (w / 2))
    # Fourier: R(phi) pasa por lateral (0), esquina (45°), tapa (90°), base (-90°)
    Rt, Rs, Rc, Rb = (R_ROLL_TOP * S, R_ROLL_SIDE * S, R_ROLL_CORNER * S, R_ROLL_BOTTOM * S)
    c0 = (Rs + Rt + 2 * Rc) / 4 - 0.0
    # sistema: side = c0+c2+c4, top = c0-c2+c4+c1, corner = c0-c4 (+c1*0.707), bottom = c0-c2+c4-c1
    c1 = (Rt - Rb) / 2
    top_sym = (Rt + Rb) / 2
    c2 = (Rs - top_sym) / 2
    c0 = (Rs + top_sym) / 4 + Rc / 2
    c4 = (Rs + top_sym) / 4 - Rc / 2
    R_front = c0 + c1 * np.sin(phi) + c2 * np.cos(2 * phi) + c4 * np.cos(4 * phi)
    R_back = R_front * ROLL_BACK_FACTOR

    # hueco frontal y túnel
    hw_in = w / 2 - T_SIDE * S
    hh_in = h / 2 - T_TOP * S
    z_open_top, z_open_bot = hh_in, -hh_in
    d_open = rounded_rect(X, Z, hw_in, hh_in, R_CORNER_IN * S)
    tan_draft = math.tan(math.radians(DRAFT_DEG))
    floor_base = z_open_bot - FLOOR_STEP * S
    ridge = (0.5 + 0.5 * np.cos(2 * np.pi * X / (SLAT_PITCH * S))) ** 2
    z_floor = floor_base + SLAT_HEIGHT * S * ridge
    y_tunnel0 = yf - T_LIP * S

    # patas (en xy)
    feet = [(sx * FOOT_X * S, sy * FOOT_Y * S) for sx in (-1, 1) for sy in (-1, 1)]
    foot_top = -h / 2 + FOOT_EMBED * S

    for j, y in enumerate(gy):
        # 1) escala "almohada" de la sección
        if y >= WAIST_Y * S:
            u = (y - WAIST_Y * S) / (yf - WAIST_Y * S)
            s = 1 - (DROP_FRONT * S / (h / 2)) * u * u
        else:
            u = (WAIST_Y * S - y) / (WAIST_Y * S - yb)
            s = 1 - (DROP_BACK * S / (h / 2)) * u * u
        ix = (X / s - gx2[0]) / fine
        iz = (Z / s - gz2[0]) / fine
        d_out = map_coordinates(sdf2, [ix, iz], order=1, mode="nearest") * s

        # 2) rollover frontal/trasero de radio variable
        yy = np.float64(y)
        ins_f = np.where(yy > yf - R_front,
                         R_front - np.sqrt(np.maximum(R_front ** 2 - (yy - (yf - R_front)) ** 2, 0)), 0.0)
        ins_b = np.where(yy < yb + R_back,
                         R_back - np.sqrt(np.maximum(R_back ** 2 - (yy - (yb + R_back)) ** 2, 0)), 0.0)
        body = d_out + ins_f + ins_b
        body = np.maximum(body, np.maximum(yy - yf, yb - yy))

        # 3) hueco: labio frontal (perfil del hueco) o túnel
        if y > y_tunnel0:
            d_hole = d_open
        else:
            back = (y_tunnel0 - y)
            span = (y_tunnel0 - yb)
            bulge = CONCAVE * S * math.sin(math.pi * min(max(back / span, 0), 1))
            shrink = back * tan_draft - bulge
            top = z_open_top - shrink
            bot = floor_base
            hh_t = (top - bot) / 2
            zc = (top + bot) / 2
            d_rr = rounded_rect(X, Z - zc, hw_in - shrink, hh_t, R_CORNER_TUNNEL * S)
            d_hole = np.maximum(d_rr, z_floor - Z)
        solid = np.maximum(body, rounded_intersection(yy - yf, -d_hole, FILLET_IN * S))

        # 4) patas
        for fx, fy in feet:
            dr = np.sqrt((X - fx) ** 2 + (yy - fy) ** 2) - FOOT_R * S
            dz = np.maximum(foot_bottom - Z, Z - foot_top)
            solid = np.minimum(solid, np.maximum(dr, dz))

        vol[:, j, :] = solid.astype(np.float32)

    print(f"  campo listo en {time.time() - t0:.1f}s")

    verts, faces, normals, _ = measure.marching_cubes(vol, level=0.0, spacing=(step, step, step))
    verts += np.array([gx[0], gy[0], gz[0]])
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
    mesh.fix_normals()
    print(f"  malla: {len(mesh.faces)} caras, watertight={mesh.is_watertight}, vol={mesh.volume:.0f} mm³ "
          f"en {time.time() - t0:.1f}s")

    os.makedirs(out_dir, exist_ok=True)
    stl = os.path.join(out_dir, "stadium_console.stl")
    mesh.export(stl)
    info = {
        "H": h, "W": w, "D": d, "step": step, "faces": int(len(mesh.faces)),
        "watertight": bool(mesh.is_watertight), "volume_mm3": float(mesh.volume),
        "bbox_min": mesh.bounds[0].tolist(), "bbox_max": mesh.bounds[1].tolist(),
        "band_top_mm": (T_TOP - R_ROLL_TOP - FILLET_IN) * S,
        "band_bottom_mm": (T_TOP - R_ROLL_BOTTOM - FILLET_IN) * S,
        "band_side_mm": (T_SIDE - R_ROLL_SIDE - FILLET_IN) * S,
    }
    with open(os.path.join(out_dir, "stadium_console.json"), "w") as f:
        json.dump(info, f, indent=2)
    print(json.dumps(info, indent=2))
    return stl


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", type=float, default=0.5, help="paso del voxel (mm)")
    ap.add_argument("--scale", type=float, default=1.0, help="factor de escala (1.0 → H = 100 mm)")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "output"))
    a = ap.parse_args()
    build(a.step, a.scale, a.out)
