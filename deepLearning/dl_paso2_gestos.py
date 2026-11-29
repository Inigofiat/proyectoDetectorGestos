"""
Deep Learning · Paso 2 · Del esqueleto al gesto (reglas con ángulos) y del gesto al robot

Con los 21 puntos de MediaPipe se mira qué dedos están estirados y, con eso, el gesto.
En visión clásica cada gesto necesitaba su propio truco (valles, separación, punto lateral...);
aquí cada dedo se mira por separado y todos los gestos salen de la misma tabla:

    gesto            pulgar  índice  corazón  anular  meñique     acción
    puño               0       0       0        0       0         PARADA_EMERGENCIA
    uno                0       1       0        0       0         AUMENTAR_VELOCIDAD
    dos (V)            0       1       1        0       0         DISMINUIR_VELOCIDAD
    tres               0       1       1        1       0         FINALIZAR
    palma              1       1       1        1       1         INICIAR
    ele (L)            1       1       0        0       0         COLOR_NEGRO
    rock               0       1       0        0       1         COLOR_ROJO
    cuatro             0       1       1        1       1         COLOR_AZUL

    - dedos largos: estirado si el ángulo en la articulación del medio (nudillo-medio-punta)
      es casi recto (> 160°), como el ángulo de la rodilla en las sentadillas de la Práctica 5
    - pulgar: se dobla hacia la palma, así que se mira si su punta (4) está lejos del nudillo
      del meñique (17), medido en anchos de palma

El robot, la confirmación por frames y el panel son los mismos que en visionClasica/paso6_gesto.py.

Uso:  python deepLearning/dl_paso2_gestos.py      (q o ESC para salir)
"""
import math
import os
import time
import urllib.request

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mpt
from mediapipe.tasks.python import vision

CAMARA = 1                             # 0 = cámara del portátil, 1 = webcam USB

# modelo de MediaPipe (Práctica 5); se descarga si no está en models/
CARPETA = os.path.dirname(os.path.abspath(__file__))
MODELO = os.path.join(CARPETA, '..', 'models', 'mano.task')
URL = ('https://storage.googleapis.com/mediapipe-models/hand_landmarker/'
       'hand_landmarker/float16/latest/hand_landmarker.task')
if not os.path.exists(MODELO):
    os.makedirs(os.path.dirname(MODELO), exist_ok=True)
    urllib.request.urlretrieve(URL, MODELO)


def a_mp(img_rgb):
    """Imagen de numpy (RGB) -> imagen de MediaPipe (Práctica 5)."""
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(img_rgb))


CONEXIONES = [(c.start, c.end) for c in vision.HandLandmarksConnections.HAND_CONNECTIONS]
opciones = vision.HandLandmarkerOptions(
    base_options=mpt.BaseOptions(model_asset_path=MODELO),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.7)     # más exigente: mejor 'sin mano' que una mano inventada
detector = vision.HandLandmarker.create_from_options(opciones)


def angulo(a, b, c, W=1, H=1):
    """Ángulo en b (grados) formado por a-b-c (Práctica 5). W y H pasan de 0-1 a píxeles."""
    v1 = ((a.x - b.x) * W, (a.y - b.y) * H)
    v2 = ((c.x - b.x) * W, (c.y - b.y) * H)
    coseno = (v1[0] * v2[0] + v1[1] * v2[1]) / (math.hypot(*v1) * math.hypot(*v2) + 1e-9)
    return math.degrees(math.acos(max(-1, min(1, coseno))))


def distancia(a, b, W=1, H=1):
    """Distancia en píxeles entre dos puntos de MediaPipe."""
    return math.hypot((a.x - b.x) * W, (a.y - b.y) * H)


UMBRAL_DEDO = 160      # grados: un dedo estirado es casi una línea recta (180°); doblado, < 120°
UMBRAL_PULGAR = 1.2    # pulgar fuera si su punta se aleja del meñique 1,2 anchos de palma

# los cuatro dedos largos: (nudillo, articulación del medio, punta)
DEDOS = {'indice': (5, 6, 8), 'corazon': (9, 10, 12), 'anular': (13, 14, 16), 'menique': (17, 18, 20)}


def dedo_estirado(puntos, nudillo, medio, punta, W, H):
    """True si el ángulo en la articulación del medio es casi recto."""
    return angulo(puntos[nudillo], puntos[medio], puntos[punta], W, H) > UMBRAL_DEDO


def pulgar_fuera(puntos, W, H):
    """True si la punta del pulgar (4) está lejos del nudillo del meñique (17), en anchos de palma
    (distancia 5-17), para que no dependa de lo cerca que esté la mano de la cámara."""
    ancho_palma = distancia(puntos[5], puntos[17], W, H)
    return distancia(puntos[4], puntos[17], W, H) > UMBRAL_PULGAR * ancho_palma


# (pulgar, índice, corazón, anular, meñique) -> gesto
PATRON_A_GESTO = {
    (0, 0, 0, 0, 0): 'puno',
    (0, 1, 0, 0, 0): 'uno',
    (0, 1, 1, 0, 0): 'dos',
    (0, 1, 1, 1, 0): 'tres',
    (1, 1, 1, 1, 1): 'palma',
    (1, 1, 0, 0, 0): 'ele',
    (0, 1, 0, 0, 1): 'rock',
    (0, 1, 1, 1, 1): 'cuatro',
}

# ------------------------------------------------------------ el robot (igual que en paso6_gesto.py)
GESTO_A_ACCION = {'nada': 'NINGUNA',
                  'palma': 'INICIAR', 'puno': 'PARADA_EMERGENCIA', 'tres': 'FINALIZAR',
                  'uno': 'AUMENTAR_VELOCIDAD', 'dos': 'DISMINUIR_VELOCIDAD',
                  'ele': 'COLOR_NEGRO', 'rock': 'COLOR_ROJO', 'cuatro': 'COLOR_AZUL'}
FRAMES_NECESARIOS = {'puno': 3, 'tres': 25, 'uno': 8, 'dos': 8, 'palma': 8, 'nada': 1,
                     'ele': 10, 'rock': 10, 'cuatro': 10}
estado, velocidad, color = 'REPOSO', 30, 'NEGRO'
COLORES_BGR = {'NEGRO': (40, 40, 40), 'ROJO': (0, 0, 255), 'AZUL': (255, 80, 0)}
candidato, cuenta, ultima_orden = 'nada', 0, ''


def actualizar_robot(estado, velocidad, color, accion):
    """Máquina de estados del robot (como actualizar() de la Práctica 5)."""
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


cap = cv2.VideoCapture(CAMARA, cv2.CAP_DSHOW)
inicio = time.time()
t_ant, fps = time.time(), 0.0

while True:
    ok, frame = cap.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)
    H, W = frame.shape[:2]

    resultado = detector.detect_for_video(a_mp(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)),
                                          int((time.time() - inicio) * 1000))

    gesto, patron = 'nada', None
    if resultado.hand_landmarks:
        puntos = resultado.hand_landmarks[0]
        px = [(int(p.x * W), int(p.y * H)) for p in puntos]
        for a, b in CONEXIONES:                                       # esqueleto
            cv2.line(frame, px[a], px[b], (217, 105, 46), 3, cv2.LINE_AA)
        for p in px:
            cv2.circle(frame, p, 5, (30, 42, 54), -1, cv2.LINE_AA)

        # patrón de los 5 dedos: 1 = estirado, 0 = doblado
        largos = [int(dedo_estirado(puntos, n, m, t, W, H)) for n, m, t in DEDOS.values()]
        pulgar = int(pulgar_fuera(puntos, W, H))
        patron = tuple([pulgar] + largos)

        # puntas de los dedos estirados, en verde
        for estirado, punta in zip(patron, (4, 8, 12, 16, 20)):
            if estirado:
                cv2.circle(frame, px[punta], 10, (0, 255, 0), -1, cv2.LINE_AA)

        gesto = PATRON_A_GESTO.get(patron, 'nada')                   # patrón raro -> 'nada'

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

    # FPS suavizados
    ahora = time.time()
    fps = 0.9 * fps + 0.1 / max(ahora - t_ant, 1e-6)
    t_ant = ahora

    # panel del robot (arriba) y banda inferior semitransparentes
    color_estado = {'REPOSO': (200, 200, 200), 'DIBUJANDO': (0, 200, 0),
                    'PARADO': (0, 0, 255), 'FINALIZADO': (255, 150, 0)}[estado]
    panel = frame.copy()
    cv2.rectangle(panel, (15, 15), (430, 165), (30, 30, 30), -1)
    cv2.rectangle(panel, (0, H - 70), (W, H), (30, 30, 30), -1)
    frame = cv2.addWeighted(panel, 0.65, frame, 0.35, 0)
    cv2.circle(frame, (45, 55), 14, color_estado, -1)
    cv2.putText(frame, estado, (72, 67), cv2.FONT_HERSHEY_SIMPLEX, 1.1, color_estado, 3)
    cv2.rectangle(frame, (31, 92), (59, 120), COLORES_BGR[color], -1)
    cv2.rectangle(frame, (31, 92), (59, 120), (255, 255, 255), 1)
    cv2.putText(frame, f'{color.lower()}    {velocidad} %', (72, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(frame, ultima_orden, (31, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (170, 170, 170), 1)

    # abajo: gesto, patrón de dedos, FPS y barra de confirmación
    necesarios = FRAMES_NECESARIOS.get(candidato, 8)
    progreso = min(cuenta / necesarios, 1.0) if candidato != 'nada' else 0.0
    cv2.rectangle(frame, (20, H - 22), (W - 20, H - 12), (80, 80, 80), -1)
    cv2.rectangle(frame, (20, H - 22), (20 + int((W - 40) * progreso), H - 12), (0, 255, 255), -1)
    linea = 'sin mano' if patron is None else f'{gesto}    dedos {patron}'
    cv2.putText(frame, f'{linea}    {fps:.0f} FPS', (20, H - 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (0, 255, 255), 2, cv2.LINE_AA)

    cv2.imshow('Camara', frame)
    if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
        break

detector.close()
cap.release()
cv2.destroyAllWindows()
