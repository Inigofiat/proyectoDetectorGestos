"""
Paso 3 · Limpieza de la máscara de piel

La máscara del paso 2 tiene puntos blancos sueltos (ruido, fondo con color parecido a la piel)
y agujeros negros dentro de la mano (sombras, brillos). Aquí se limpia hasta quedar una sola
mancha blanca y rellena, la mano:

    1. Suavizar la imagen antes de mirar el color     (filtro Gaussiano)
    2. Apertura: borra los puntos sueltos              (morfología)
    3. Cierre: tapa los agujeros pequeños              (morfología)
    4. Quedarse con la mancha más grande, rellena      (contornos)
    5. Decidir si hay mano o el recuadro está vacío

Uso:  python visionClasica/paso3_limpiar.py      (q o ESC para salir)
La ventana 'Pasos' muestra, de izquierda a derecha: piel | apertura | cierre | final.
"""
import cv2
import numpy as np

CAMARA = 1                             # 0 = cámara del portátil, 1 = webcam USB

cap = cv2.VideoCapture(CAMARA, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

# barras para ajustar los umbrales de piel
cv2.namedWindow('Pasos')
nada = lambda v: None
cv2.createTrackbar('Cr min', 'Pasos', 150, 255, nada)
cv2.createTrackbar('Cr max', 'Pasos', 176, 255, nada)
cv2.createTrackbar('Cb min', 'Pasos', 77, 255, nada)
cv2.createTrackbar('Cb max', 'Pasos', 127, 255, nada)


def en_fila(imagenes, tam=300):
    """Pone varias máscaras una al lado de otra, a tam x tam píxeles."""
    return np.hstack([cv2.resize(im, (tam, tam)) for im in imagenes])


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

    cr_min, cr_max = cv2.getTrackbarPos('Cr min', 'Pasos'), cv2.getTrackbarPos('Cr max', 'Pasos')
    cb_min, cb_max = cv2.getTrackbarPos('Cb min', 'Pasos'), cv2.getTrackbarPos('Cb max', 'Pasos')

    # 1. suavizar: un píxel suelto de color raro se mezcla con sus vecinos
    suave = cv2.GaussianBlur(roi, (5, 5), 0)

    # máscara de piel (paso 2) sobre la imagen suavizada
    ycrcb = cv2.cvtColor(suave, cv2.COLOR_BGR2YCrCb)
    cr, cb = ycrcb[..., 1], ycrcb[..., 2]
    es_piel = (cr_min <= cr) & (cr <= cr_max) & (cb_min <= cb) & (cb <= cb_max)
    piel = es_piel.astype(np.uint8) * 255

    # elementos estructurantes con forma de elipse
    k_pequeno = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k_grande = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))

    # 2. apertura (erosión + dilatación): borra lo más pequeño que el pincel
    apertura = cv2.morphologyEx(piel, cv2.MORPH_OPEN, k_pequeno)
    # 3. cierre (dilatación + erosión): rellena los huecos pequeños
    cierre = cv2.morphologyEx(apertura, cv2.MORPH_CLOSE, k_grande)

    # 4. la mancha más grande (la mano), dibujada rellena sobre una máscara negra
    limpia = np.zeros_like(cierre)
    mano = None
    contornos, _ = cv2.findContours(cierre, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contornos:
        mano = max(contornos, key=cv2.contourArea)
        cv2.drawContours(limpia, [mano], -1, 255, -1)

    # 5. hay mano si más del 4 % del recuadro es blanco
    fraccion = (limpia > 0).mean()
    hay_mano = fraccion > 0.04

    texto = f'mano: SI ({fraccion:.0%})' if hay_mano else f'mano: no ({fraccion:.0%})'
    cv2.putText(frame, texto, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                (0, 255, 0) if hay_mano else (0, 0, 255), 3)
    cv2.imshow('Camara', frame)
    cv2.imshow('Pasos', en_fila([piel, apertura, cierre, limpia]))
    if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
        break

cap.release()
cv2.destroyAllWindows()