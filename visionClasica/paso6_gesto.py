"""
Paso 6 · Del número de dedos al gesto, y del gesto a la orden del robot

El paso 5 cuenta dedos en cada frame, y el número a veces salta (3, 3, 2, 3...). El robot no
puede recibir una orden por un frame suelto mal contado, así que:
    1. dedos -> gesto        (0 = puno, 1 = uno, 2 = dos, 3 = tres, 4 = cuatro, 5 = palma)
    2. gesto -> acción       (palma = INICIAR, puno = PARADA_EMERGENCIA, ...)
    3. confirmación:         el gesto solo cuenta si se mantiene varios frames seguidos,
                             y la orden se manda una sola vez
    4. máquina de estados del robot: REPOSO -> DIBUJANDO <-> PARADO -> FINALIZADO

Fase 2 · un gesto para cada rotulador:
    rock 🤘 = rojo   (índice y meñique: 1 valle con las puntas muy separadas)
    cuatro  = azul   (los cuatro dedos con el pulgar doblado: 3 valles)
    L       = negro  (índice arriba y pulgar saliendo hacia un lado)

Uso:  python visionClasica/paso6_gesto.py      (q o ESC para salir · c para calibrar la piel)
"""
import math
import os
import urllib.request

import cv2
import numpy as np

CAMARA = 1                             # 0 = cámara del portátil, 1 = webcam USB

cap = cv2.VideoCapture(CAMARA, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

CR_MIN, CR_MAX, CB_MIN, CB_MAX = 140, 176, 77, 127
k_pequeno = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
k_grande = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))

# detector de caras Haar (Práctica 4); se descarga si no está en models/
RUTA_HAAR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'models',
                         'haarcascade_frontalface_default.xml')
GH = 'https://raw.githubusercontent.com/opencv/opencv/4.x/data/haarcascades'
if not os.path.exists(RUTA_HAAR):
    os.makedirs(os.path.dirname(RUTA_HAAR), exist_ok=True)
    urllib.request.urlretrieve(f'{GH}/haarcascade_frontalface_default.xml', RUTA_HAAR)
caras_haar = cv2.CascadeClassifier(RUTA_HAAR) if hasattr(cv2, 'CascadeClassifier') else None
if caras_haar is None:
    print('AVISO: este OpenCV no tiene Haar (CascadeClassifier). Instala opencv-contrib-python.')

# barras: umbrales de piel y filtros de los gestos (x10 porque las barras solo dan enteros)
cv2.namedWindow('Ajustes', cv2.WINDOW_NORMAL)
nada = lambda v: None
cv2.createTrackbar('Cr min', 'Ajustes', CR_MIN, 255, nada)
cv2.createTrackbar('Cr max', 'Ajustes', CR_MAX, 255, nada)
cv2.createTrackbar('Cb min', 'Ajustes', CB_MIN, 255, nada)
cv2.createTrackbar('Cb max', 'Ajustes', CB_MAX, 255, nada)
cv2.createTrackbar('Profund x10', 'Ajustes', 6, 20, nada)     # 0.6 radios de palma
cv2.createTrackbar('Angulo max', 'Ajustes', 90, 180, nada)    # grados
cv2.createTrackbar('Altura x10', 'Ajustes', 20, 40, nada)     # 2.0 radios (uno vs puño)
cv2.createTrackbar('Sep rock x10', 'Ajustes', 16, 40, nada)   # 1.6 radios entre las puntas: más = rock
cv2.createTrackbar('Dist L x10', 'Ajustes', 20, 50, nada)     # el pulgar de la L sale 2.0 radios a un lado


def angulo_px(a, b, c):
    """Ángulo en b (grados) formado por a-b-c, con puntos (x, y) en píxeles (angulo() de la Práctica 5)."""
    v1 = (a[0] - b[0], a[1] - b[1])
    v2 = (c[0] - b[0], c[1] - b[1])
    coseno = (v1[0] * v2[0] + v1[1] * v2[1]) / (math.hypot(*v1) * math.hypot(*v2) + 1e-9)
    return math.degrees(math.acos(max(-1, min(1, coseno))))


def zona_calibracion(roi):
    """Recuadro pequeño en el centro del recuadro de la mano, donde se pone la palma para calibrar."""
    h, w = roi.shape[:2]
    return int(0.40 * w), int(0.50 * h), int(0.60 * w), int(0.70 * h)


def calibrar_piel(roi):
    """Mide el Cr y el Cb de la palma en la zona de calibración. Usa los percentiles 5 y 95
    para que unos pocos píxeles de pared o de sombra no ensanchen el rango."""
    xa, ya, xb, yb = zona_calibracion(roi)
    zona = cv2.cvtColor(cv2.GaussianBlur(roi, (5, 5), 0), cv2.COLOR_BGR2YCrCb)[ya:yb, xa:xb]
    cr_z, cb_z = zona[..., 1], zona[..., 2]
    cr_min, cr_max = int(np.percentile(cr_z, 5)) - 3, int(np.percentile(cr_z, 95)) + 3
    cb_min, cb_max = int(np.percentile(cb_z, 5)) - 3, int(np.percentile(cb_z, 95)) + 3
    if cr_min <= 130 and cb_max >= 126:
        print('AVISO: el rango incluye el blanco/gris (Cr 128, Cb 128): la pared puede salir como piel. '
              'Tapa bien el recuadro gris con la palma y vuelve a pulsar c.')
    return max(0, cr_min), min(255, cr_max), max(0, cb_min), min(255, cb_max)


# ------------------------------------------------------------ gestos y acciones
DEDOS_A_GESTO = {0: 'puno', 1: 'uno', 2: 'dos', 3: 'tres', 4: 'cuatro', 5: 'palma'}

GESTO_A_ACCION = {'nada': 'NINGUNA',
                  'palma': 'INICIAR', 'puno': 'PARADA_EMERGENCIA', 'tres': 'FINALIZAR',
                  'uno': 'AUMENTAR_VELOCIDAD', 'dos': 'DISMINUIR_VELOCIDAD',
                  'ele': 'COLOR_NEGRO', 'rock': 'COLOR_ROJO', 'cuatro': 'COLOR_AZUL'}

# frames seguidos para confirmar cada gesto: la parada reacciona rápido; finalizar (irreversible)
# pide casi un segundo
FRAMES_NECESARIOS = {'puno': 3, 'tres': 25, 'uno': 8, 'dos': 8, 'palma': 8, 'nada': 1,
                     'ele': 10, 'rock': 10, 'cuatro': 10}

# estado del robot
estado, velocidad = 'REPOSO', 30               # velocidad en % (como el speed slider del UR3e)
color = 'NEGRO'                                # rotulador puesto al empezar
COLORES_BGR = {'NEGRO': (40, 40, 40), 'ROJO': (0, 0, 255), 'AZUL': (255, 80, 0)}
candidato, cuenta = 'nada', 0                  # gesto que se está manteniendo y cuántos frames lleva
ultima_orden = ''


def actualizar_robot(estado, velocidad, color, accion):
    """Máquina de estados del robot (como actualizar() del contador de sentadillas de la Práctica 5):
    recibe el estado y la acción, y devuelve el estado nuevo. Un cambio de color mientras dibuja
    hace que el robot acabe el segmento, cambie de rotulador y siga desde ese punto."""
    if accion == 'INICIAR' and estado in ('REPOSO', 'PARADO', 'FINALIZADO'):
        estado = 'DIBUJANDO'
    elif accion == 'PARADA_EMERGENCIA' and estado == 'DIBUJANDO':
        estado = 'PARADO'
    elif accion == 'FINALIZAR' and estado != 'FINALIZADO':
        estado = 'FINALIZADO'
    elif accion == 'AUMENTAR_VELOCIDAD' and estado == 'DIBUJANDO':
        velocidad = min(velocidad + 10, 100)
    elif accion == 'DISMINUIR_VELOCIDAD' and estado == 'DIBUJANDO':
        velocidad = max(velocidad - 10, 10)
    elif accion.startswith('COLOR_') and estado == 'DIBUJANDO':
        nuevo = accion.replace('COLOR_', '')
        if nuevo != color:
            color = nuevo
    return estado, velocidad, color


while True:
    ok, frame = cap.read()
    if not ok:
        break

    frame = cv2.flip(frame, 1)

    CR_MIN, CR_MAX = cv2.getTrackbarPos('Cr min', 'Ajustes'), cv2.getTrackbarPos('Cr max', 'Ajustes')
    CB_MIN, CB_MAX = cv2.getTrackbarPos('Cb min', 'Ajustes'), cv2.getTrackbarPos('Cb max', 'Ajustes')
    PROF = cv2.getTrackbarPos('Profund x10', 'Ajustes') / 10
    ANG_MAX = cv2.getTrackbarPos('Angulo max', 'Ajustes')
    ALTURA = cv2.getTrackbarPos('Altura x10', 'Ajustes') / 10
    SEP_ROCK = cv2.getTrackbarPos('Sep rock x10', 'Ajustes') / 10
    DIST_L = cv2.getTrackbarPos('Dist L x10', 'Ajustes') / 10

    # recuadro de la mano (paso 1)
    H, W = frame.shape[:2]
    lado = int(0.70 * H)
    x1 = int(0.95 * W)
    x0 = x1 - lado
    y0 = int(0.25 * H)
    y1 = y0 + lado
    roi = frame[y0:y1, x0:x1].copy()
    cv2.rectangle(frame, (x0, y0), (x1, y1), (0, 255, 255), 3)

    # máscara de piel (paso 2)
    ycrcb = cv2.cvtColor(cv2.GaussianBlur(roi, (5, 5), 0), cv2.COLOR_BGR2YCrCb)
    cr, cb = ycrcb[..., 1], ycrcb[..., 2]
    piel = ((CR_MIN <= cr) & (cr <= CR_MAX) & (CB_MIN <= cb) & (cb <= CB_MAX)).astype(np.uint8) * 255

    # borrar las caras de la máscara (Práctica 4: scaleFactor=1.1, minNeighbors=5)
    if caras_haar is not None:
        gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        caras = caras_haar.detectMultiScale(gris, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
        for (x, y, w, h) in caras:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 3)
            cx0, cx1 = max(0, x - x0 - w // 10), min(lado, x - x0 + w + w // 10)
            cy0, cy1 = max(0, y - y0 - h // 5), min(lado, y - y0 + int(h * 1.4))
            if cx0 < cx1 and cy0 < cy1:
                piel[cy0:cy1, cx0:cx1] = 0

    # limpieza y mancha más grande (paso 3)
    cierre = cv2.morphologyEx(cv2.morphologyEx(piel, cv2.MORPH_OPEN, k_pequeno), cv2.MORPH_CLOSE, k_grande)
    limpia = np.zeros_like(cierre)
    mano = None
    contornos, _ = cv2.findContours(cierre, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contornos:
        mano = max(contornos, key=cv2.contourArea)
        cv2.drawContours(limpia, [mano], -1, 255, -1)
    fraccion = (limpia > 0).mean()
    hay_mano = 0.04 < fraccion < 0.85      # más del 85 %: se ha colado el fondo

    vis = roi.copy()
    xa, ya, xb, yb = zona_calibracion(roi)
    cv2.rectangle(vis, (xa, ya), (xb, yb), (200, 200, 200), 1)
    texto = 'sin mano' if fraccion <= 0.04 else ('FONDO COMO PIEL: recalibra (c)' if not hay_mano else '')
    dedos = 0
    valle_ancho, puntas_valle = False, None
    separacion, lateral = 0.0, 0.0
    pulgar_fuera = ambas_arriba = False
    huecos = 0

    if hay_mano:
        # centro y radio de la palma (paso 4)
        dist = cv2.distanceTransform(limpia, cv2.DIST_L2, 5)
        _, r, _, centro = cv2.minMaxLoc(dist)
        cv2.circle(vis, centro, int(r), (255, 0, 255), 2)
        cv2.drawContours(vis, [mano], -1, (0, 255, 0), 2)

        # defectos de convexidad sobre el contorno simplificado (paso 5)
        epsilon = 0.005 * cv2.arcLength(mano, True)
        mano_s = cv2.approxPolyDP(mano, epsilon, True)
        indices = np.sort(cv2.convexHull(mano_s, returnPoints=False), axis=0)
        try:
            defectos = cv2.convexityDefects(mano_s, indices)
        except cv2.error:
            defectos = None

        valles = 0
        if defectos is not None:
            for s, e, f, d in defectos.reshape(-1, 4):
                inicio = tuple(mano_s[s][0])
                fin = tuple(mano_s[e][0])
                lejos = tuple(mano_s[f][0])
                profundidad = d / 256
                ang = angulo_px(inicio, lejos, fin)

                # valle entre dedos: profundo, estrecho y por encima de la parte baja de la palma
                if profundidad > PROF * r and ang < ANG_MAX and lejos[1] < centro[1] + 0.5 * r:
                    valles += 1
                    puntas_valle = (inicio, fin)
                    cv2.circle(vis, lejos, 8, (255, 0, 0), -1)
                    cv2.circle(vis, inicio, 8, (0, 0, 255), -1)
                    cv2.circle(vis, fin, 8, (0, 0, 255), -1)
                # valle ancho (pulgar de lado e índice): hondo pero más abierto, con las puntas lejos
                elif (profundidad > PROF * r and ang < 150 and lejos[1] < centro[1] + 0.5 * r
                      and math.dist(inicio, fin) > DIST_L * r):
                    valle_ancho = True
                    puntas_valle = (inicio, fin)
                    cv2.circle(vis, lejos, 8, (0, 255, 255), -1)

        if valles > 0:
            dedos = min(valles + 1, 5)
        else:
            punta_y = mano[:, :, 1].min()
            altura = centro[1] - punta_y
            dedos = 1 if altura > ALTURA * r else 0

        huecos = valles + (1 if valle_ancho else 0)

        # rock frente a V: separación entre las dos puntas (en radios de palma) y ambas muy arriba
        if huecos == 1 and puntas_valle is not None:
            separacion = math.dist(puntas_valle[0], puntas_valle[1]) / r
            punta_baja = max(puntas_valle, key=lambda p: p[1])
            ambas_arriba = punta_baja[1] < centro[1] - 1.5 * r

        # L: el índice arriba y el pulgar saliendo hacia un lado a la altura de la palma.
        # Se busca el punto del contorno más alejado hacia un lado dentro de una franja a la
        # altura de la palma (la franja no baja mucho para no coger el brazo).
        pts = mano.reshape(-1, 2)
        altura_max = centro[1] - pts[:, 1].min()
        franja = pts[(pts[:, 1] > centro[1] - 1.0 * r) & (pts[:, 1] < centro[1] + 0.6 * r)]
        if len(franja) > 0:
            pulgar = franja[np.argmax(np.abs(franja[:, 0] - centro[0]))]
            lateral = abs(int(pulgar[0]) - centro[0]) / r
            pulgar_fuera = valles <= 1 and altura_max > ALTURA * r and lateral > DIST_L
            if pulgar_fuera:
                cv2.circle(vis, (int(pulgar[0]), int(pulgar[1])), 12, (255, 255, 0), -1)

        texto = f'dedos: {dedos}   (valles: {valles})'

    # gesto: primero la L, después el rock y si no, según el número de dedos
    gesto = 'nada'
    if hay_mano:
        if pulgar_fuera:
            gesto = 'ele'
        elif huecos == 1 and ambas_arriba and separacion > SEP_ROCK:
            gesto = 'rock'
        else:
            gesto = DEDOS_A_GESTO.get(dedos, 'nada')
    accion = GESTO_A_ACCION.get(gesto, 'NINGUNA')

    # confirmación: frames seguidos con el mismo gesto; con == la orden se manda una sola vez
    if gesto == candidato:
        cuenta += 1
    else:
        candidato, cuenta = gesto, 1
    confirmado = cuenta == FRAMES_NECESARIOS.get(gesto, 8)

    if confirmado and accion != 'NINGUNA':
        antes = (estado, velocidad, color)
        estado, velocidad, color = actualizar_robot(estado, velocidad, color, accion)
        if (estado, velocidad, color) != antes:
            ultima_orden = accion.replace('_', ' ').lower()
            print(f'[ROBOT] {accion}: {antes[0]} -> {estado}  (velocidad {velocidad} %, color {color})')
        else:
            print(f'[ROBOT] {accion} ignorada en estado {estado}')

    # ventana 'Camara': barra de confirmación, gesto y panel del robot
    necesarios = FRAMES_NECESARIOS.get(candidato, 8)
    progreso = min(cuenta / necesarios, 1.0) if candidato != 'nada' else 0.0
    cv2.rectangle(frame, (x0, y1 + 10), (x1, y1 + 26), (80, 80, 80), -1)
    cv2.rectangle(frame, (x0, y1 + 10), (x0 + int((x1 - x0) * progreso), y1 + 26), (0, 255, 255), -1)
    if gesto != 'nada':
        (tw, th), _ = cv2.getTextSize(gesto, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)
        cv2.rectangle(frame, (x0, y1 + 32), (x0 + tw + 16, y1 + 44 + th), (30, 30, 30), -1)
        cv2.putText(frame, gesto, (x0 + 8, y1 + 38 + th), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)

    color_estado = {'REPOSO': (200, 200, 200), 'DIBUJANDO': (0, 200, 0),
                    'PARADO': (0, 0, 255), 'FINALIZADO': (255, 150, 0)}[estado]
    panel = frame.copy()
    cv2.rectangle(panel, (15, 15), (430, 165), (30, 30, 30), -1)
    frame = cv2.addWeighted(panel, 0.65, frame, 0.35, 0)
    cv2.circle(frame, (45, 55), 14, color_estado, -1)
    cv2.putText(frame, estado, (72, 67), cv2.FONT_HERSHEY_SIMPLEX, 1.1, color_estado, 3)
    cv2.rectangle(frame, (31, 92), (59, 120), COLORES_BGR[color], -1)
    cv2.rectangle(frame, (31, 92), (59, 120), (255, 255, 255), 1)
    cv2.putText(frame, f'{color.lower()}    {velocidad} %', (72, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(frame, ultima_orden, (31, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (170, 170, 170), 1)

    # ventana 'Mano': información técnica para ajustar
    cv2.rectangle(vis, (0, 0), (vis.shape[1], 76), (30, 30, 30), -1)
    for k, linea in enumerate([texto,
                               f'separacion {separacion:.1f} r  pulgar {lateral:.1f} r  '
                               f'L {"si" if pulgar_fuera else "no"}',
                               f'Cr {CR_MIN}-{CR_MAX}  Cb {CB_MIN}-{CB_MAX}   c = calibrar']):
        cv2.putText(vis, linea, (8, 22 + 22 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)

    cv2.imshow('Camara', frame)
    cv2.imshow('Mano', vis)
    cv2.imshow('Ajustes', limpia)
    tecla = cv2.waitKey(1) & 0xFF
    if tecla in (ord('q'), 27):
        break
    if tecla == ord('c'):
        CR_MIN, CR_MAX, CB_MIN, CB_MAX = calibrar_piel(roi)
        for nombre, v in zip(['Cr min', 'Cr max', 'Cb min', 'Cb max'], [CR_MIN, CR_MAX, CB_MIN, CB_MAX]):
            cv2.setTrackbarPos(nombre, 'Ajustes', v)
        print(f'Piel calibrada: Cr {CR_MIN}-{CR_MAX}   Cb {CB_MIN}-{CB_MAX}')

cap.release()
cv2.destroyAllWindows()