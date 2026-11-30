"""
Deep Learning · Paso 5 · La CNN en directo con la cámara, controlando el robot

Usa la ResNet18 entrenada en el paso 4 (models/gestos_resnet18.pth). En cada frame se recorta
el recuadro (el mismo del paso 3), se pasa por tf_val y la red da una probabilidad para cada
gesto (softmax). Se toma la más alta; si no llega a CONFIANZA_MIN, se considera 'nada' para no
mandar órdenes por error.

El robot, la confirmación por frames y el panel son los mismos que en visionClasica/paso6_gesto.py
y en dl_paso2_gestos.py, así que los tres métodos se comparan con el mismo programa.

Necesita el modelo entrenado: ejecuta antes dl_paso3_capturar.py y dl_paso4_entrenar.py.

Uso:  python deepLearning/dl_paso5_en_vivo.py      (q o ESC para salir)
"""
import os
import time

import cv2
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

CAMARA = 1                             # 0 = cámara del portátil, 1 = webcam USB
CONFIANZA_MIN = 0.70                   # por debajo, la red no está segura -> 'nada'

CARPETA = os.path.dirname(os.path.abspath(__file__))
MODELO = os.path.join(CARPETA, '..', 'models', 'gestos_resnet18.pth')
if not os.path.exists(MODELO):
    raise SystemExit(f'No existe {os.path.abspath(MODELO)}. '
                     'Graba fotos con dl_paso3_capturar.py y entrena con dl_paso4_entrenar.py.')

# cargar la red: la misma arquitectura, la misma cabeza y los pesos entrenados (Práctica 2)
guardado = torch.load(MODELO, map_location='cpu')
clases = guardado['clases']
modelo = models.resnet18(weights=None)
modelo.fc = nn.Linear(modelo.fc.in_features, len(clases))
modelo.load_state_dict(guardado['pesos'])
modelo.eval()
torch.set_num_threads(os.cpu_count() or 4)
print('Clases:', clases)

# la misma transformación que en validación (paso 4)
media, desv = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
tf_val = transforms.Compose([
    transforms.Resize(256), transforms.CenterCrop(224),
    transforms.ToTensor(), transforms.Normalize(media, desv)])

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
t_ant, fps = time.time(), 0.0

while True:
    ok, frame = cap.read()
    if not ok:
        break
    frame = cv2.flip(frame, 1)
    H, W = frame.shape[:2]

    # el mismo recuadro que en el paso 3, reducido a 224 x 224 como las fotos guardadas
    lado = int(0.70 * H)
    x0, y0 = W - lado - int(0.05 * W), int(0.12 * H)
    x1, y1 = x0 + lado, y0 + lado
    roi = cv2.resize(frame[y0:y1, x0:x1], (224, 224))

    # la red: BGR -> RGB (PIL, como ImageFolder), tf_val y softmax sobre un lote de 1 foto
    img = Image.fromarray(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB))
    with torch.no_grad():
        prob = torch.softmax(modelo(tf_val(img)[None]), dim=1)[0]
    confianza, indice = prob.max(0)
    confianza = confianza.item()
    gesto = clases[indice.item()] if confianza >= CONFIANZA_MIN else 'nada'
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

    # panel del robot, semitransparente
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

    # recuadro, barra de confirmación y lo que dice la red con su probabilidad
    cv2.rectangle(frame, (x0, y0), (x1, y1), (0, 255, 255), 2)
    necesarios = FRAMES_NECESARIOS.get(candidato, 8)
    progreso = min(cuenta / necesarios, 1.0) if candidato != 'nada' else 0.0
    cv2.rectangle(frame, (x0, y1 + 10), (x1, y1 + 26), (80, 80, 80), -1)
    cv2.rectangle(frame, (x0, y1 + 10), (x0 + int((x1 - x0) * progreso), y1 + 26), (0, 255, 255), -1)
    texto = f'{clases[indice.item()]} {confianza:.0%}'
    if confianza < CONFIANZA_MIN:
        texto += '  (no seguro -> nada)'
    (tw, th), _ = cv2.getTextSize(texto, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
    cv2.rectangle(frame, (x0, y1 + 32), (x0 + tw + 16, y1 + 44 + th), (30, 30, 30), -1)
    cv2.putText(frame, texto, (x0 + 8, y1 + 38 + th), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
    cv2.putText(frame, f'{fps:.0f} FPS', (W - 120, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

    cv2.imshow('Camara', frame)
    if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
        break

cap.release()
cv2.destroyAllWindows()
