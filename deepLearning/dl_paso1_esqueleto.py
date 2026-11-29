"""
Deep Learning · Paso 1 · El esqueleto de la mano con MediaPipe

En vez de buscar la piel y contar valles (visión clásica), una red ya entrenada
(MediaPipe Hand Landmarker) da directamente los 21 puntos de la mano. No hay que calibrar
colores, y la cara o el fondo no se confunden con la mano.

Los 21 puntos:

            8   12  16  20          puntas:      4 pulgar, 8 índice, 12 corazón, 16 anular, 20 meñique
            7   11  15  19          articulación del medio (PIP): 6, 10, 14, 18
       4    6   10  14  18          nudillos (MCP): 5, 9, 13, 17
        3   5   9   13  17          pulgar: 1, 2, 3, 4
          2                         0 = muñeca
            1
               0

Cada punto tiene .x e .y entre 0 y 1 (fracción del ancho y del alto de la imagen) y .z (profundidad).

Uso:  python deepLearning/dl_paso1_esqueleto.py      (q o ESC para salir)
"""
import os
import time
import urllib.request

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mpt
from mediapipe.tasks.python import vision

CAMARA = 1                             # 0 = cámara del portátil, 1 = webcam USB

# modelo de MediaPipe (el mismo de la Práctica 5); se descarga si no está en models/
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


# parejas de puntos que se unen con una línea (Práctica 5)
CONEXIONES = [(c.start, c.end) for c in vision.HandLandmarksConnections.HAND_CONNECTIONS]

# detector en modo VIDEO: busca la mano una vez y luego la sigue (más rápido que IMAGE)
opciones = vision.HandLandmarkerOptions(base_options=mpt.BaseOptions(model_asset_path=MODELO),
                                        running_mode=vision.RunningMode.VIDEO,
                                        num_hands=1)
detector = vision.HandLandmarker.create_from_options(opciones)

cap = cv2.VideoCapture(CAMARA, cv2.CAP_DSHOW)
inicio = time.time()
t_ant, fps = time.time(), 0.0

while True:
    ok, frame = cap.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)
    H, W = frame.shape[:2]

    # OpenCV da BGR y MediaPipe quiere RGB
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    imagen_mp = a_mp(rgb)

    # en modo VIDEO cada frame lleva su instante en milisegundos (siempre creciente)
    ms = int((time.time() - inicio) * 1000)
    resultado = detector.detect_for_video(imagen_mp, ms)

    vis = frame.copy()
    texto = 'sin mano'

    if resultado.hand_landmarks:
        puntos = resultado.hand_landmarks[0]                   # la primera mano: 21 puntos
        px = [(int(p.x * W), int(p.y * H)) for p in puntos]    # de 0-1 a píxeles

        for a, b in CONEXIONES:                                # los "huesos"
            cv2.line(vis, px[a], px[b], (217, 105, 46), 3, cv2.LINE_AA)
        for i, p in enumerate(px):                             # las articulaciones con su número
            cv2.circle(vis, p, 6, (30, 42, 54), -1, cv2.LINE_AA)
            cv2.putText(vis, str(i), (p[0] + 6, p[1] - 6), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, (255, 255, 255), 1, cv2.LINE_AA)

        # mano derecha o izquierda (con la imagen volteada puede salir al revés)
        lado = resultado.handedness[0][0].category_name
        texto = f'mano {lado}   indice (8) en {px[8]}'

    # FPS suavizados
    ahora = time.time()
    fps = 0.9 * fps + 0.1 / max(ahora - t_ant, 1e-6)
    t_ant = ahora

    cv2.rectangle(vis, (0, 0), (W, 40), (30, 30, 30), -1)
    cv2.putText(vis, f'{texto}   {fps:.0f} FPS', (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                (0, 255, 255), 2, cv2.LINE_AA)
    cv2.imshow('Esqueleto', vis)
    if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
        break

detector.close()
cap.release()
cv2.destroyAllWindows()