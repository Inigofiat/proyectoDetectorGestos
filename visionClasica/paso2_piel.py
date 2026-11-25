"""
Paso 2 · Segmentación de piel en YCrCb

A partir del recuadro del paso 1 se obtiene una máscara en blanco y negro: la piel sale
blanca (255) y el resto negro (0).

En BGR el color de la piel cambia mucho con la luz. En YCrCb la luz va casi toda al
canal Y (brillo) y el color va en Cr (cuánto rojo) y Cb (cuánto azul), que cambian poco
entre una zona iluminada y una en sombra. Un píxel se considera piel si su Cr y su Cb
están dentro de un rango (Práctica 4: 133 <= Cr <= 173 y 77 <= Cb <= 127).

Uso:  python visionClasica/paso2_piel.py      (q o ESC para salir)
Las 4 barras de la ventana 'Piel' ajustan los umbrales en directo.
"""
import cv2
import numpy as np

CAMARA = 1                             # 0 = cámara del portátil, 1 = webcam USB

cap = cv2.VideoCapture(CAMARA, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

# barras para ajustar los umbrales de piel
cv2.namedWindow('Piel')
nada = lambda v: None
cv2.createTrackbar('Cr min', 'Piel', 150, 255, nada)
cv2.createTrackbar('Cr max', 'Piel', 176, 255, nada)
cv2.createTrackbar('Cb min', 'Piel', 77, 255, nada)
cv2.createTrackbar('Cb max', 'Piel', 127, 255, nada)

while True:
    ok, frame = cap.read()
    if not ok:
        break

    # recuadro de la mano (paso 1)
    frame = cv2.flip(frame, 1)
    H, W = frame.shape[:2]
    lado = int(0.70 * H)
    x1 = int(0.95 * W)
    x0 = x1 - lado
    y0 = int(0.12 * H)
    y1 = y0 + lado
    roi = frame[y0:y1, x0:x1].copy()
    cv2.rectangle(frame, (x0, y0), (x1, y1), (0, 255, 255), 3)

    cr_min = cv2.getTrackbarPos('Cr min', 'Piel')
    cr_max = cv2.getTrackbarPos('Cr max', 'Piel')
    cb_min = cv2.getTrackbarPos('Cb min', 'Piel')
    cb_max = cv2.getTrackbarPos('Cb max', 'Piel')

    # BGR -> YCrCb y separar los canales Cr y Cb
    ycrcb = cv2.cvtColor(roi, cv2.COLOR_BGR2YCrCb)
    cr = ycrcb[..., 1]
    cb = ycrcb[..., 2]

    # un píxel es piel si Cr y Cb están dentro del rango
    es_piel = (cr_min <= cr) & (cr <= cr_max) & (cb_min <= cb) & (cb <= cb_max)
    mascara = es_piel.astype(np.uint8) * 255     # True/False -> 255/0
    fraccion = es_piel.mean()                    # fracción del recuadro que es piel

    cv2.putText(frame, f'piel en el recuadro: {fraccion:.0%}', (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
    cv2.imshow('Camara', frame)
    cv2.imshow('Canales Cr | Cb', np.hstack([cr, cb]))
    cv2.imshow('Piel', mascara)
    if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
        break

cap.release()
cv2.destroyAllWindows()
