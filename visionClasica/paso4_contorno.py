"""
Paso 4 · Contorno, envolvente convexa y centro de la palma

A partir de la máscara limpia del paso 3 se mide la forma de la mano:
    - su contorno (el borde)
    - su envolvente convexa (como una goma elástica alrededor de la mano)
    - la solidez = área de la mano / área de la envolvente  (puño ~0,9 · mano abierta ~0,6)
    - el centro y el radio de la palma (el círculo más grande que cabe dentro de la mano)
    - el centro de masas (centroide), para compararlo con el centro de la palma

Uso:  python visionClasica/paso4_contorno.py      (q o ESC para salir)
Ventanas: 'Camara', 'Mano' (dibujos sobre el recuadro) y 'Distancias' (transformada de distancia).
"""
import cv2
import numpy as np

CAMARA = 1                             # 0 = cámara del portátil, 1 = webcam USB

cap = cv2.VideoCapture(CAMARA, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

CR_MIN, CR_MAX, CB_MIN, CB_MAX = 140, 176, 77, 127
k_pequeno = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
k_grande = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))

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
    y0 = int(0.25 * H)
    y1 = y0 + lado
    roi = frame[y0:y1, x0:x1].copy()
    cv2.rectangle(frame, (x0, y0), (x1, y1), (0, 255, 255), 3)

    # máscara de piel limpia (pasos 2 y 3)
    ycrcb = cv2.cvtColor(cv2.GaussianBlur(roi, (5, 5), 0), cv2.COLOR_BGR2YCrCb)
    cr, cb = ycrcb[..., 1], ycrcb[..., 2]
    piel = ((CR_MIN <= cr) & (cr <= CR_MAX) & (CB_MIN <= cb) & (cb <= CB_MAX)).astype(np.uint8) * 255
    apertura = cv2.morphologyEx(piel, cv2.MORPH_OPEN, k_pequeno)
    cierre = cv2.morphologyEx(apertura, cv2.MORPH_CLOSE, k_grande)

    limpia = np.zeros_like(cierre)
    mano = None
    contornos, _ = cv2.findContours(cierre, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contornos:
        mano = max(contornos, key=cv2.contourArea)
        cv2.drawContours(limpia, [mano], -1, 255, -1)
    fraccion = (limpia > 0).mean()
    hay_mano = fraccion > 0.04

    vis = roi.copy()
    dist_vis = np.zeros(limpia.shape, np.uint8)
    texto = 'sin mano'

    if hay_mano:
        # contorno de la mano (verde) y envolvente convexa (azul claro)
        cv2.drawContours(vis, [mano], -1, (0, 143, 57), 2)
        hull = cv2.convexHull(mano)
        cv2.drawContours(vis, [hull], -1, (255, 200, 0), 2)

        # solidez: cuanto más huecos entre los dedos, más baja
        area = cv2.contourArea(mano)
        area_hull = cv2.contourArea(hull)
        solidez = area / area_hull if area_hull > 0 else 0.0

        # centro y radio de la palma: el punto más alejado del borde (transformada de distancia)
        dist = cv2.distanceTransform(limpia, cv2.DIST_L2, 5)
        _, r, _, centro = cv2.minMaxLoc(dist)

        # centro de masas con los momentos del contorno
        M = cv2.moments(mano)
        cx = int(M['m10'] / M['m00'])
        cy = int(M['m01'] / M['m00'])

        centro = (int(centro[0]), int(centro[1]))
        cv2.circle(vis, centro, int(r), (255, 0, 255), 2)          # círculo de la palma
        cv2.circle(vis, centro, 6, (255, 0, 255), -1)              # centro de la palma
        cv2.circle(vis, (cx, cy), 6, (0, 0, 255), -1)              # centroide
        if dist.max() > 0:
            dist_vis = (dist / dist.max() * 255).astype(np.uint8)
        texto = f'solidez {solidez:.2f}   radio palma {r:.0f} px'

    cv2.putText(frame, texto, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
    cv2.imshow('Camara', frame)
    cv2.imshow('Mano', vis)
    cv2.imshow('Distancias', dist_vis)
    if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
        break

cap.release()
cv2.destroyAllWindows()