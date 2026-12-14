# Análisis — Fountain hydraulics

## Problema
Una fuente de sobremesa impresa en 3D tiene geometría fija: si la lluvia gotea mal, el agua toca el techo o la bomba queda al aire, se descubre después de imprimir (horas de filamento). Este script responde antes, sobre la **malla final real** y no sobre las cotas de diseño.

## Enfoque
1. **Medir, no suponer:** áreas de lámina libre, longitud y sección del canal (sección en lágrima), cresta y techo efectivo se miden sobre el STL con `trimesh`/`shapely`.
2. **Horquilla en vez de un número:** el caudal de la lluvia depende del modelo de orificio, así que se calculan tres (Torricelli con Cd 0,62 como cota superior; con contrapresión capilar 2σ/d como estimación central; goteo de Tate como inferior). El punto de funcionamiento se resuelve por bisección para cada modelo y para tres curvas de bomba (`Hmax` 0,5/0,8/1,1 m), porque la ficha solo da el caudal libre.
3. **Avisos accionables:** cada punto marca columna insuficiente frente a la retención capilar, lámina tocando el techo, bomba poco sumergida o bomba que no llega.

## Qué dice el resultado de referencia (bomba 95 L/h, versión v2)
- Con los modelos superior y central, la lluvia funciona (chorro continuo hasta la rejilla, Weber 7,5, caída 74 mm), salvo el caso de bomba débil con Torricelli: columna 17,7 mm < 1,3× la retención capilar (14,7 mm) → goteo irregular.
- El modelo de goteo inferior deja la lluvia en ~8 L/h y casi todo el caudal pasa por el rebosadero (hasta 71 L/h); ahí aparece «bomba poco sumergida».
- El rebosadero admite 89 L/h en lámina libre y 110 L/h ahogado: cubre el peor excedente (71 L/h).
- Se debe rellenar con la bomba parada; en marcha, al parar el nivel sube 2,0 mm desde la marca (z 38,0), es decir, hasta z 40,0, por encima del labio del marco (z 39,5).

## Verificación
- Se reprodujo el análisis completo con un entorno limpio (Python 3.14, dependencias de `requirements.txt`) sobre el STL de la versión v2 y el JSON resultante **coincide con el guardado** (comparación numérica con tolerancia 1e-6).
- No hay medidas físicas: ver limitaciones.

## Limitaciones
- **Sin calibrar con agua real.** Los coeficientes (Cd de orificio 0,62, Cd de vertedero 1,84, factor de cresta oblicua 0,85, rugosidad FDM ×1,5) vienen de criterios y literatura estándar. La curva de la bomba es lineal supuesta. La horquilla de lluvia es ancha (8–71 L/h) precisamente porque el modelo no está validado.
- El script **no es autónomo**: depende del generador de la fuente y de un STL de 45 MB que no se publica.
- Una versión anterior del generador (v1) es incompatible con este script (falta `OPEN_Z`); por eso se publica v2.
- Agua a 20 °C; sin efectos de aire atrapado ni de pared rugosa fuera del factor global.

## Qué demuestra
Modelado físico aplicado a diseño para fabricación (hidráulica, tensión superficial, rotura de chorro), cuantificación explícita de la incertidumbre y comprobación reproducible de un resultado numérico.
