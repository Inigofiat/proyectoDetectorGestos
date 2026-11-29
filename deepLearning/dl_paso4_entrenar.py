"""
Deep Learning · Paso 4 · Entrenamiento de una ResNet18 con transfer learning

Enseña a una CNN a reconocer los 9 gestos a partir de las fotos del paso 3. No se entrena desde
cero: se parte de una ResNet18 preentrenada con ImageNet y solo se reentrena el final
(Prácticas 2 y 3):

    Fase 1: red congelada, se entrena solo la última capa (fc)         lr = 1e-3
    Fase 2: fine-tuning, se descongela también layer4                  lr = 1e-4

En cada fase hay early stopping y se guarda siempre el mejor modelo en validación.
Al acabar muestra el acierto, la matriz de confusión y guarda models/gestos_resnet18.pth,
que usa el paso 5.

Separación de train y validación:
    TODAS_80_20 = True   el 80 % de cada gesto en cada persona y sesión entrena y el 20 % valida.
                         La red aprende de todas las condiciones, pero la nota es optimista
                         (fotos consecutivas muy parecidas en train y en validación).
    TODAS_80_20 = False  separación honesta, automática:
                           - 2 personas o más: valida con una persona que la red no ha visto
                           - 1 persona y 2 sesiones o más: valida con la última sesión
                           - 1 persona y 1 sesión: el último 20 % de cada gesto

En CPU tarda unos 10-20 minutos con ~1.500 fotos. La primera vez descarga los pesos de la
ResNet18 (unos 45 MB).

Uso:  python deepLearning/dl_paso4_entrenar.py
"""
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms

CARPETA = os.path.dirname(os.path.abspath(__file__))
DATOS = os.path.join(CARPETA, '..', 'data', 'gestos')
SALIDA = os.path.join(CARPETA, '..', 'models', 'gestos_resnet18.pth')

TODAS_80_20 = True        # ver arriba
VALIDAR_CON = None        # con TODAS_80_20 = False: None = automático, o el nombre de una persona
EPOCAS_FASE1, EPOCAS_FASE2 = 8, 8
PACIENCIA = 3             # early stopping: parar tras 3 épocas sin mejorar en validación
LOTE = 32


# ------------------------------------------------------------ Práctica 3
def fijar_semilla(semilla=42):
    """Mismos números «al azar» en cada ejecución."""
    random.seed(semilla); np.random.seed(semilla); torch.manual_seed(semilla)


def una_epoca(modelo, dl, entrenar, perdida_fn, optim, dev):
    """Una pasada por todos los lotes; si entrenar es True, ajusta los pesos."""
    modelo.train(entrenar)
    total, aciertos, suma = 0, 0, 0.0
    with torch.set_grad_enabled(entrenar):
        for x, y in dl:
            x, y = x.to(dev), y.to(dev)
            salida = modelo(x)                          # forward: predecir
            perdida = perdida_fn(salida, y)             # medir el error
            if entrenar:
                optim.zero_grad(); perdida.backward()   # backward: gradientes
                optim.step()                            # ajustar los pesos
            suma += perdida.item() * len(y)
            aciertos += (salida.argmax(1) == y).sum().item()
            total += len(y)
    return suma / total, aciertos / total


def entrenar_con_early_stopping(modelo, train_dl, val_dl, perdida_fn, optim, dev, epocas, paciencia,
                                mejor, nombre=''):
    """Bucle de entrenamiento con early stopping. 'mejor' se comparte entre las dos fases para
    quedarse siempre con el mejor modelo en validación."""
    sin_mejora = 0
    for epoca in range(1, epocas + 1):
        t = time.time()
        p_tr, a_tr = una_epoca(modelo, train_dl, True, perdida_fn, optim, dev)
        p_va, a_va = una_epoca(modelo, val_dl, False, perdida_fn, optim, dev)
        marca = ''
        if a_va > mejor['acc']:
            mejor['acc'] = a_va
            mejor['estado'] = {k: v.detach().cpu().clone() for k, v in modelo.state_dict().items()}
            sin_mejora, marca = 0, '  <- guardado'
        else:
            sin_mejora += 1
        print(f'[{nombre}] Época {epoca}: pérdida {p_tr:.3f} / {p_va:.3f} · '
              f'acierto {a_tr:.0%} / {a_va:.0%}  ({time.time() - t:.0f} s){marca}')
        if sin_mejora == paciencia:
            print(f'Paro: {paciencia} épocas sin mejorar en validación')
            break
    return mejor


fijar_semilla()
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.set_num_threads(os.cpu_count() or 4)
print('Dispositivo:', dev)

# transformaciones (Práctica 2): con data augmentation para entrenar, sin nada al azar para validar.
# Sin RandomHorizontalFlip: se graba con las dos manos y la imagen ya viene volteada.
media, desv = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]       # las de ImageNet
tf_train = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),          # más cerca o más lejos
    transforms.RandomRotation(15),                                # un poco girada
    transforms.ColorJitter(brightness=0.3, contrast=0.3),         # otra luz
    transforms.ToTensor(),
    transforms.Normalize(media, desv)])
tf_val = transforms.Compose([
    transforms.Resize(256), transforms.CenterCrop(224),
    transforms.ToTensor(), transforms.Normalize(media, desv)])

# las mismas fotos dos veces: una con tf_train y otra con tf_val (Práctica 2)
ds_train = datasets.ImageFolder(DATOS, transform=tf_train)
ds_val = datasets.ImageFolder(DATOS, transform=tf_val)
clases = ds_train.classes                     # nombres de las carpetas, en orden alfabético
print('Clases:', clases)

# de cada foto: persona, sesión y número (del nombre: inigo_1_0007.jpg)
info = []
for ruta, etiqueta in ds_train.samples:
    persona, sesion, numero = os.path.splitext(os.path.basename(ruta))[0].split('_')
    info.append((persona, int(sesion), int(numero), etiqueta))
personas = sorted({p for p, _, _, _ in info})
sesiones = sorted({s for _, s, _, _ in info})
print('Personas:', personas, '  sesiones:', sesiones)


def ultimo_20(info, grupo_de):
    """Divide en train/validación: en cada grupo, el último 20 % del rango de números va a
    validación. Se usa el rango (del primero al último) porque cada sesión sigue numerando
    después de la anterior (p. ej. la sesión 2 de 'uno' va del 155 al 355)."""
    primero, ultimo = {}, {}
    for fila in info:
        g, numero = grupo_de(fila), fila[2]
        primero[g] = min(primero.get(g, numero), numero)
        ultimo[g] = max(ultimo.get(g, numero), numero)
    tr, va = [], []
    for i, fila in enumerate(info):
        g = grupo_de(fila)
        corte = primero[g] + 0.8 * (ultimo[g] - primero[g])
        (va if fila[2] >= corte else tr).append(i)
    return tr, va


if TODAS_80_20:
    print('Validación: el último 20 % de cada gesto en cada persona y sesión (nota optimista).')
    idx_train, idx_val = ultimo_20(info, lambda f: (f[0], f[1], f[3]))
elif VALIDAR_CON or len(personas) >= 2:
    quien = VALIDAR_CON or personas[-1]
    print(f'Validación: la persona "{quien}" (la red no ha visto su mano)')
    idx_val = [i for i, f in enumerate(info) if f[0] == quien]
    idx_train = [i for i, f in enumerate(info) if f[0] != quien]
elif len(sesiones) >= 2:
    print(f'Validación: la sesión {max(sesiones)} (otra luz o sitio)')
    idx_val = [i for i, f in enumerate(info) if f[1] == max(sesiones)]
    idx_train = [i for i, f in enumerate(info) if f[1] != max(sesiones)]
else:
    print('Validación: el último 20 % de cada gesto (misma persona y luz: nota optimista).')
    idx_train, idx_val = ultimo_20(info, lambda f: f[3])
print(f'{len(idx_train)} fotos para entrenar, {len(idx_val)} para validar')

# num_workers=0: en Windows, con más, a veces se cuelga
train_dl = DataLoader(Subset(ds_train, idx_train), batch_size=LOTE, shuffle=True, num_workers=0)
val_dl = DataLoader(Subset(ds_val, idx_val), batch_size=LOTE, shuffle=False, num_workers=0)

# ResNet18 preentrenada y congelada, con una cabeza nueva de len(clases) salidas (Práctica 2)
modelo = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
for p in modelo.parameters():
    p.requires_grad = False
modelo.fc = nn.Linear(modelo.fc.in_features, len(clases))
modelo = modelo.to(dev)

perdida_fn = nn.CrossEntropyLoss()
mejor = {'acc': -1.0, 'estado': None}

# fase 1: solo la cabeza
optim = torch.optim.Adam(modelo.fc.parameters(), lr=1e-3)
mejor = entrenar_con_early_stopping(modelo, train_dl, val_dl, perdida_fn, optim, dev,
                                    EPOCAS_FASE1, PACIENCIA, mejor, nombre='fase 1: fc')

# fase 2: fine-tuning de layer4 con un lr 10 veces más bajo para no estropear lo que ya sabe
for p in modelo.layer4.parameters():
    p.requires_grad = True
optim = torch.optim.Adam(list(modelo.layer4.parameters()) + list(modelo.fc.parameters()), lr=1e-4)
mejor = entrenar_con_early_stopping(modelo, train_dl, val_dl, perdida_fn, optim, dev,
                                    EPOCAS_FASE2, PACIENCIA, mejor, nombre='fase 2: layer4')

# resultados con el mejor modelo de las dos fases
modelo.load_state_dict(mejor['estado'])
modelo.eval()
reales, predichas = [], []
with torch.no_grad():
    for x, y in val_dl:
        predichas += modelo(x.to(dev)).argmax(1).cpu().tolist()
        reales += y.tolist()

# matriz de confusión: fila = gesto real, columna = lo que ha dicho la red
n = len(clases)
matriz = np.zeros((n, n), int)
for r, p in zip(reales, predichas):
    matriz[r, p] += 1
print(f'\nAcierto en validación: {mejor["acc"]:.1%}\n')
print('Matriz de confusión (fila = real, columna = predicha)')
print(' ' * 8 + ''.join(f'{c[:6]:>7}' for c in clases))
for i, c in enumerate(clases):
    print(f'{c:>8}' + ''.join(f'{v:7d}' for v in matriz[i]) +
          f'    acierto {matriz[i, i] / max(matriz[i].sum(), 1):.0%}')

# guardar pesos, clases y arquitectura (Práctica 2)
os.makedirs(os.path.dirname(SALIDA), exist_ok=True)
torch.save({'pesos': modelo.state_dict(), 'clases': clases, 'arq': 'resnet18'}, SALIDA)
print(f'\nModelo guardado en {os.path.abspath(SALIDA)}')
