"""
Deep Learning · Paso 3 · Captura de un dataset de imágenes para entrenar una CNN

Guarda fotos del recuadro de la mano, una carpeta por gesto, que es la estructura que lee
ImageFolder (Práctica 2):

    data/gestos/
        cuatro/   inigo_1_0000.jpg  inigo_1_0001.jpg ...
        dos/
        ele/
        nada/
        palma/
        puno/
        rock/
        tres/
        uno/

El nombre de cada foto lleva la persona y la sesión: el paso 4 los usa para separar train y
validación. Las fotos se guardan a 224 x 224 en JPG, el tamaño que usa la ResNet18.

Cómo se usa:
    1. Pon tu nombre en PERSONA y el número de SESION (otra sesión = otra luz, sitio o ropa).
    2. Pulsa la tecla del gesto y pon la mano dentro del recuadro.
    3. ESPACIO o s = guardar una foto.   a = guardado automático (una foto cada INTERVALO segundos).
       Mientras graba, mueve la mano: más cerca, más lejos, girada, a los lados...
    4. 'nada' = recuadro vacío, brazo, cara, mano relajada... todo lo que NO es un gesto.
    5. Unas 200-300 fotos por gesto, persona y sesión.

Teclas:  n nada   p puño   1 uno   2 dos   3 tres   5 palma   l ele   r rock   4 cuatro
         ESPACIO / s guardar     a automático on/off     q salir

Basado en capturar.py (carpeta ArUco del curso): mismas teclas ESPACIO/s, a y q.

Uso:  python deepLearning/dl_paso3_capturar.py
"""
import os
import time

import cv2

CAMARA = 1                             # 0 = cámara del portátil, 1 = webcam USB
PERSONA = 'inigo'                      # sin espacios, ni '_', ni ñ ni tildes (cv2.imwrite falla en Windows)
SESION = 1                             # cambia el número si cambias de luz, sitio o ropa
INTERVALO = 0.2                        # guardado automático: una foto cada 0,2 s
TAM = 224                              # tamaño de las fotos (el de la ResNet18)

CARPETA = os.path.dirname(os.path.abspath(__file__))
DATOS = os.path.join(CARPETA, '..', 'data', 'gestos')

TECLAS = {ord('n'): 'nada', ord('p'): 'puno', ord('1'): 'uno', ord('2'): 'dos', ord('3'): 'tres',
          ord('5'): 'palma', ord('l'): 'ele', ord('r'): 'rock', ord('4'): 'cuatro'}

# una carpeta por clase
for clase in TECLAS.values():
    os.makedirs(os.path.join(DATOS, clase), exist_ok=True)

# fotos que ya hay en cada carpeta, para seguir numerando sin pisar las anteriores
cuenta = {c: len(os.listdir(os.path.join(DATOS, c))) for c in TECLAS.values()}

clase, auto, ultima = 'nada', False, 0.0
cap = cv2.VideoCapture(CAMARA, cv2.CAP_DSHOW)

while True:
    ok, frame = cap.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)
    H, W = frame.shape[:2]

    # recuadro: lado 70 % del alto, a la derecha con un margen del 5 % del ancho
    lado = int(0.70 * H)
    x0 = W - lado - int(0.05 * W)
    y0 = int(0.12 * H)
    x1, y1 = x0 + lado, y0 + lado
    roi = frame[y0:y1, x0:x1].copy()

    # guardar: por tecla o en automático cada INTERVALO segundos
    tecla = cv2.waitKey(1) & 0xFF
    guardar_ahora = tecla in (ord(' '), ord('s'))
    ahora = time.time()
    if guardar_ahora or (auto and ahora - ultima >= INTERVALO):
        nombre = f'{PERSONA}_{SESION}_{cuenta[clase]:04d}.jpg'
        foto = cv2.resize(roi, (TAM, TAM))
        if cv2.imwrite(os.path.join(DATOS, clase, nombre), foto, [cv2.IMWRITE_JPEG_QUALITY, 95]):
            cuenta[clase] += 1
        else:                                          # imwrite devuelve False si no ha podido
            print('No se ha podido guardar la foto: ¿disco lleno? ¿ñ o tildes en la ruta?')
            auto = False
        ultima = ahora

    if tecla in (ord('q'), 27):
        break
    if tecla == ord('a'):
        auto = not auto
    if tecla in TECLAS:
        clase = TECLAS[tecla]
        auto = False                       # al cambiar de clase se para, para no mezclar

    color = (0, 0, 255) if auto else (0, 255, 255)
    cv2.rectangle(frame, (x0, y0), (x1, y1), color, 3)
    cv2.rectangle(frame, (0, 0), (W, 70), (30, 30, 30), -1)
    estado = 'AUTOMATICO' if auto else 'ESPACIO = foto,  a = automatico'
    cv2.putText(frame, f'{PERSONA} (sesion {SESION})   clase: {clase}   {estado}', (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)
    resumen = '  '.join(f'{c} {n}' for c, n in cuenta.items())
    cv2.putText(frame, resumen, (10, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imshow('Capturar', frame)

cap.release()
cv2.destroyAllWindows()
print(f'Fotos en {os.path.abspath(DATOS)}')
print(cuenta)
