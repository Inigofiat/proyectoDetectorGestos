"""
Paso 6 · De los dedos al gesto y a la orden

El paso 5 da un número de dedos en cada frame, y ese número puede fallar en un frame suelto.
Para no mandar una orden equivocada al robot se hacen tres cosas:

    1. Votar:     el gesto es el número de dedos más repetido en los últimos VENTANA frames.
    2. Confirmar: la orden solo se da si el mismo gesto se mantiene FRAMES_CONFIRMAR frames
                  seguidos (~0,7 s). El puño (PARAR) necesita menos: parar debe ser rápido.
    3. Mapear:    cada gesto tiene una orden en el diccionario ORDENES.

La orden salta UNA sola vez por gesto mantenido. Para repetirla hay que cambiar de gesto o
quitar la mano del recuadro y volver a ponerla. Una barra verde muestra cuánto falta para
confirmar el gesto.

Dedos (paso 5): mano abierta 4 valles -> 5 · tres dedos 2 valles -> 3 · dos dedos 1 valle -> 2
· uno o puño 0 valles -> se distinguen por la altura de la mano sobre la palma.
La cara también es piel: se detecta con Haar (Práctica 4) y se borra de la máscara.
Tecla c: calibra la piel con la palma puesta en el recuadro gris.

Uso:  python visionClasica/paso6_gestos.py      (q o ESC para salir)
"""
import math
import os
import urllib.request
from collections import Counter, deque

import cv2
import numpy as np

CAMARA = 0                             # 0 = cámara del portátil, 1 = webcam USB

# --- paso 6: votación, confirmación y órdenes -------------------------------------------
VENTANA = 10                           # frames sobre los que se vota
FRAMES_CONFIRMAR = 20                  # frames seguidos con el mismo gesto para dar la orden (~0,7 s)
FRAMES_PARAR = 5                       # el puño (0 dedos) se confirma antes: parar debe ser rápido
ORDENES = {                            # cambia las órdenes por las que quieras para el UR3e
    0: 'PARAR',
    1: 'SUBIR',
    2: 'BAJAR',
    3: 'IZQUIERDA',
    4: 'DERECHA',
    5: 'ABRIR PINZA',
}
historial = deque(maxlen=VENTANA)      # últimos números de dedos
estable = None                         # gesto ganador de la votación
contador = 0                           # frames seguidos con ese gesto
orden_activa = ''                      # última orden dada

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

# barras: umbrales de piel y filtros de los valles (x10 porque las barras solo dan enteros)
cv2.namedWindow('Ajustes', cv2.WINDOW_NORMAL)
nada = lambda v: None
cv2.createTrackbar('Cr min', 'Ajustes', CR_MIN, 255, nada)
cv2.createTrackbar('Cr max', 'Ajustes', CR_MAX, 255, nada)
cv2.createTrackbar('Cb min', 'Ajustes', CB_MIN, 255, nada)
cv2.createTrackbar('Cb max', 'Ajustes', CB_MAX, 255, nada)
cv2.createTrackbar('Profund x10', 'Ajustes', 6, 20, nada)     # 6 -> 0.6 radios de palma
cv2.createTrackbar('Angulo max', 'Ajustes', 90, 180, nada)    # grados
cv2.createTrackbar('Altura x10', 'Ajustes', 20, 40, nada)     # 20 -> 2.0 radios (uno vs puño)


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
            # de coordenadas de la imagen entera a las del recuadro, un poco más grande (cuello)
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
    progreso = 0.0                         # 0 a 1: cuánto falta para confirmar el gesto

    if hay_mano:
        # centro y radio de la palma (paso 4)
        dist = cv2.distanceTransform(limpia, cv2.DIST_L2, 5)
        _, r, _, centro = cv2.minMaxLoc(dist)
        cv2.circle(vis, centro, int(r), (255, 0, 255), 2)
        cv2.drawContours(vis, [mano], -1, (0, 255, 0), 2)

        # simplificar el contorno para quitar los "dientes" de ruido
        epsilon = 0.005 * cv2.arcLength(mano, True)
        mano_s = cv2.approxPolyDP(mano, epsilon, True)

        # envolvente como índices y defectos de convexidad
        indices = cv2.convexHull(mano_s, returnPoints=False)
        indices = np.sort(indices, axis=0)
        try:
            defectos = cv2.convexityDefects(mano_s, indices)
        except cv2.error:
            defectos = None

        valles = 0
        if defectos is not None:
            for s, e, f, d in defectos.reshape(-1, 4):
                inicio = tuple(int(v) for v in mano_s[s][0])     # punta de un lado del hueco
                fin = tuple(int(v) for v in mano_s[e][0])        # punta del otro lado
                lejos = tuple(int(v) for v in mano_s[f][0])      # el valle
                profundidad = d / 256                            # OpenCV la da multiplicada por 256
                ang = angulo_px(inicio, lejos, fin)

                # valle entre dedos: profundo, estrecho y por encima de la parte baja de la palma
                if profundidad > PROF * r and ang < ANG_MAX and lejos[1] < centro[1] + 0.5 * r:
                    valles += 1
                    cv2.circle(vis, lejos, 8, (255, 0, 0), -1)
                    cv2.circle(vis, inicio, 8, (0, 0, 255), -1)
                    cv2.circle(vis, fin, 8, (0, 0, 255), -1)

        # dedos = valles + 1; sin valles, uno o puño según lo alto que sube la mano sobre la palma
        if valles > 0:
            dedos = min(valles + 1, 5)
        else:
            punta_y = mano[:, :, 1].min()
            altura = centro[1] - punta_y
            dedos = 1 if altura > ALTURA * r else 0

        texto = f'dedos: {dedos}   (valles: {valles})'

        # paso 6: votar, confirmar y dar la orden
        historial.append(dedos)
        voto = Counter(historial).most_common(1)[0][0]
        contador = contador + 1 if voto == estable else 1
        estable = voto
        necesarios = FRAMES_PARAR if estable == 0 else FRAMES_CONFIRMAR
        progreso = min(contador / necesarios, 1.0)
        if contador == necesarios:                 # salta una sola vez por gesto mantenido
            orden_activa = ORDENES[estable]
            print('ORDEN:', orden_activa)          # aquí irá el envío al robot (paso 7)
    else:
        historial.clear()
        estable = None
        contador = 0
        orden_activa = ''

    cv2.putText(frame, texto, (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 255, 255), 4)
    cv2.putText(frame, f'Cr {CR_MIN}-{CR_MAX}  Cb {CB_MIN}-{CB_MAX}   (c: calibrar con la palma en el recuadro gris)',
                (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    cv2.putText(frame, f'orden: {orden_activa}', (20, 165), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 255, 0), 3)
    cv2.rectangle(frame, (20, 185), (320, 205), (0, 255, 0), 2)                      # barra de confirmación
    cv2.rectangle(frame, (20, 185), (20 + int(300 * progreso), 205), (0, 255, 0), -1)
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
