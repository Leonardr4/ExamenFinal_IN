# Flujo CV-Lab (OpenCV + HOG + SVM lineal) · Matriz 2×4 EPP

Este módulo adapta las herramientas de `tienda-inteligente/cv-lab` (`numpy` + `opencv-python`, `HOG + cv2.ml.SVM_C_SVC` lineal) a la matriz **2×4** de 4 clases de EPP (`casco`, `chaleco`, `guante`, `bota`).

## 1. Preparar entorno Python (una sola vez)

Desde la terminal de VS Code dentro de `EXAFINALCURSO\cv-lab`:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 2. Preparar el dataset desde tus fotos en `capturas\train` y `capturas\test`

```powershell
python preparar_dataset.py
```

## 3. Entrenar y abrir el informe HTML del entrenamiento

```powershell
python entrenar_modelo.py
```

Abre `salida_ml\index.html` para ver el accuracy, matriz de confusión y errores del entrenamiento.

## 4. Predecir por nombre específico o por carpeta (secuencial)

Cada corrida crea automáticamente una carpeta secuencial (`salida_prediccion\evaluacion_01\`, `evaluacion_02\`, ...) y actualiza `salida_prediccion\index.html` con el historial:

- **Predecir una foto específica por su nombre** (busca automáticamente la imagen y su `.json` en `capturas\evaluar\`, `capturas\test\` o `capturas\train\`):

```powershell
python predecir_tablero.py captura_test_01
```

- **Predecir todas las fotos nuevas subidas a `capturas\evaluar\`** (o `capturas\test\` si está vacía):

```powershell
python predecir_tablero.py
```

- **Sobrescribir una carpeta específica** (opcional):

```powershell
python predecir_tablero.py captura_test_01 --salida salida_prediccion\prueba_fija --sobrescribir
```
