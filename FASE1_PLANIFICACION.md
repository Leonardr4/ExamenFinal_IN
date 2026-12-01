# Fase 1: Planificación y Contexto del Problema — Examen Final (Inteligencia de Negocios)

> **Configuración del proyecto:** **Control automatizado de Equipos de Protección Personal (EPP)** mediante una **matriz generadora `2 × 4` (8 casilleros)**, procesamiento con **OpenCV** y clasificación con **HOG + SVM lineal**.

---

## 1. Problema y propósito

### Situación problema
En almacenes industriales, plantas operativas y zonas de ingreso a obra, la verificación de **Equipos de Protección Personal (EPP)** en casilleros o estaciones de control (auditorías de disponibilidad por kit y conteo de inventario) se realiza de forma manual. Esto consume tiempo operativo, genera errores de registro y retrasa la detección de implementos faltantes antes del inicio de turno.

### Propósito del prototipo
Implementar un prototipo de visión por computadora capaz de identificar automáticamente **4 tipos esenciales de EPP** dentro de capturas de una **matriz de inspección `2 × 4` (8 casilleros)** usando **OpenCV** y un clasificador **HOG + SVM lineal**, con el fin de:
1. Automatizar el reconocimiento de cada casillero del tablero `2 × 4`.
2. Contabilizar cuántos implementos hay de cada categoría en la muestra evaluada.
3. Generar indicadores básicos de Inteligencia de Negocios: nivel de ocupación, equilibrio de inventario, verificación de kit completo (presencia de las 4 clases) y alerta de faltantes.

---

## 2. Selección y justificación de las cuatro clases

Se definieron exactamente **4 clases** vinculadas al problema de seguridad industrial y **visualmente diferenciables por su forma y estructura** (requisito clave porque HOG trabaja sobre gradientes en **escala de grises**, sin depender del color):

| Carpeta / Etiqueta (`class_id`) | Nombre de clase | Rasgos estructurales diferenciadores (en escala de grises) | Relación con el problema de negocio |
|---|---|---|---|
| `casco` | Casco de seguridad | Cúpula semicircular amplia, nervadura central, borde inferior recto y visera sobresaliente. | Protección craneal obligatoria; elemento crítico en control de ingreso. |
| `chaleco` | Chaleco reflectante | Silueta simétrica de torso con escote en "V", sisas laterales y franjas reflectantes en "H" o "X". | Alta visibilidad del personal en áreas de tránsito o carga. |
| `guante` | Guante de protección | Silueta asimétrica de mano abierta con 5 dedos separados y puño acanalado. | Protección manual; categoría de alta rotación y reposición frecuente. |
| `bota` | Bota de seguridad | Perfil asimétrico en forma de "L" con caña vertical, puntera reforzada y suela dentada. | Protección podal obligatoria para completar el kit básico de seguridad. |

---

## 3. Obtención de imágenes (Modalidad B: Generador propio `2 × 4`)

El equipo utiliza un **generador propio en HTML + JavaScript** (evolución directa del `shelf-generator` de `tienda-inteligente`, adaptado de `4 × 8` a **`2 × 4`**):

### Reglas de diseño del generador (alineadas a la guía §4.1.B)
1. **Matriz `2 × 4` (8 casilleros):** cada captura exportada (`PNG` + `JSON` de referencia con el mismo nombre base) representa un tablero de **2 filas × 4 columnas** con **1 objeto por casillero**.
2. **Variación independiente por casillero:** cada celda aplica variaciones aleatorias de:
   - **Posición:** desplazamiento en $X$ e $Y$ dentro del casillero.
   - **Tamaño:** variación de escala del objeto.
   - **Orientación:** rotación angular y volteo horizontal.
   - **Apariencia y fondo:** variantes de detalle estructural (3 por clase) y 4 tonos/texturas sutiles de fondo.
3. **Diferenciación por forma, no solo color:** todas las figuras son distinguibles en escala de grises (el generador incluye vista previa en escala de grises para verificarlo).
4. **Sin texto ni etiquetas en la imagen:** ni los casilleros ni las figuras incluyen nombres de clase, precios o etiquetas visibles que revelen la respuesta al clasificador.

---

## 4. Plan de imágenes y organización del dataset

### Generación desde tableros `2 × 4` hacia `dataset/train/` y `dataset/test/`
Para cumplir con la separación estricta entre entrenamiento y prueba y mantener exactamente las **4 clases** exigidas:
- Se generan **capturas `2 × 4` distintas** para `train` y para `test` (sin repetir configuraciones ni variaciones idénticas entre particiones).
- El script `preparar_dataset.py` (adaptado de `tienda-inteligente` para grilla `2 × 4`) lee cada `PNG` y su `JSON`, **recorta con OpenCV los 8 casilleros** y guarda cada recorte en su carpeta correspondiente:

```text
dataset/
├── train/
│   ├── bota/
│   ├── casco/
│   ├── chaleco/
│   └── guante/
└── test/
    ├── bota/
    ├── casco/
    ├── chaleco/
    └── guante/
```

### Cantidad planificada
- **Mínimo exigido por la guía:** 6 imágenes por clase (**4** `train` + **2** `test` = **24 recortes**), lo cual se logra con **2 tableros `2 × 4` equilibrados en `train`** (16 recortes = 4 por clase) y **1 tablero `2 × 4` equilibrado en `test`** (8 recortes = 2 por clase).
- **Meta recomendada para el equipo:** **4 tableros `2 × 4` para `train`** (**32 recortes**: 8 por clase) y **2 tableros `2 × 4` para `test`** (**16 recortes**: 4 por clase) = **48 recortes totales**, mejorando la estabilidad del modelo SVM.

| Partición | Tableros `2 × 4` (mín. / meta) | Recortes por clase (mín. / meta) | Total de recortes (mín. / meta) |
|---|---|---|---|
| `train` | 2 / 4 | 4 / 8 | 16 / 32 |
| `test` | 1 / 2 | 2 / 4 | 8 / 16 |
| **Total** | **3 / 6** | **6 / 12** | **24 / 48** |

---

## 5. Resultado esperado, flujo técnico y consulta en VS Code

### Adaptación del repositorio `tienda-inteligente` (`cv-lab`)
| Archivo de referencia (`tienda-inteligente`) | Adaptación para la matriz `2 × 4` de EPP |
|---|---|
| `shelf-generator/` (`4 × 8`, 8 productos, texto en celdas) | Nuevo `generador/` (`2 × 4`, 4 clases de EPP, variaciones aleatorias por celda, **sin texto** en los casilleros). |
| `cv-lab/preparar_dataset.py` (recorte `4 × 8` con 4 esquinas manuales) | Adaptar a **`2 × 4`** (8 casilleros) para extraer y organizar los recortes con OpenCV en `dataset/train/<clase>/` y `dataset/test/<clase>/`. |
| `cv-lab/entrenar_modelo.py` (HOG + SVM lineal, 9 clases) | Adaptar para leer `dataset/train/` y `dataset/test/` de las **4 clases de EPP**, extraer HOG en escala de grises y entrenar **SVM lineal**. |
| `cv-lab/predecir_anaqueles.py` (predicción sobre `4 × 8`) | Adaptar para evaluar recortes individuales de `test/` **y** predecir un tablero completo **`2 × 4`** nuevo en terminal de VS Code. |

### Información esperada y lectura de negocio
Al ejecutar el flujo en la **terminal de VS Code**, el sistema mostrará:
1. **Distribución del dataset:** número de recortes por clase en `train` y `test`.
2. **Evaluación sobre `test/`:** `accuracy`, precisión/recall/F1 por clase y **matriz de confusión 4×4**, junto con la interpretación de posibles confusiones (ej. por ángulos pronunciados o similitud de bordes).
3. **Resumen de inspección sobre tablero `2 × 4`:** clase predicha para cada uno de los 8 casilleros, conteo por tipo de EPP, comparación frente al JSON de referencia y alerta de clases faltantes o desbalanceadas en el tablero.
