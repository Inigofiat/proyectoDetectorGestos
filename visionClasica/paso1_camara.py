"""
Paso 1 · La cámara y el recuadro de la mano

Muestra la cámara en espejo con un recuadro amarillo a la derecha y, en otra ventana,
solo lo que hay dentro del recuadro (la zona que se analiza en los pasos siguientes).

Uso:  python visionClasica/paso1_camara.py      (q o ESC para salir)
"""
import cv2

CAMARA = 1                             # 0 = cámara del portátil, 1 = webcam USB

cap = cv2.VideoCapture(CAMARA, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

while True:
    ok, frame = cap.read()
    if not ok:
        break

    frame = cv2.flip(frame, 1)         # efecto espejo
    H, W = frame.shape[:2]

    # recuadro cuadrado: lado = 70 % del alto, a la derecha con un margen del 5 % del ancho
    lado = int(0.70 * H)
    x1 = int(W - 0.05 * W)
    x0 = x1 - lado
    y0 = int(0.12 * H)
    y1 = y0 + lado

    roi = frame[y0:y1, x0:x1].copy()   # la zona de la mano (copia: no se ve el borde amarillo)

    cv2.rectangle(frame, (x0, y0), (x1, y1), (0, 255, 255), 3)    # amarillo en BGR
    cv2.imshow('Camara', frame)
    cv2.imshow('Recuadro', roi)
    if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
        break

cap.release()
cv2.destroyAllWindows()