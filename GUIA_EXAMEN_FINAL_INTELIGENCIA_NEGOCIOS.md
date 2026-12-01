# Guía del examen final – Inteligencia de Negocios

## 1. Consigna

Cada equipo deberá definir e implementar un prototipo que resuelva un problema de negocio real o ficticio mediante la identificación y clasificación de objetos en imágenes. La solución utilizará imágenes propias, procesamiento con OpenCV y un modelo de Machine Learning entrenado por el equipo.

El proyecto debe explicar qué problema aborda, por qué necesita identificar esos objetos y qué información obtiene a partir de las predicciones.

## 2. Organización y condiciones

- Los equipos estarán conformados por **3 a 5 integrantes**.
- El examen comprende una fase de **planificación en aula** y otra de **desarrollo del prototipo en laboratorio**.
- La hora máxima de ingreso es **15:50**. Se descontará **1 punto al equipo por cada bloque completo de 5 minutos de tardanza**.
- Al finalizar el tiempo de laboratorio, el docente revisará el prototipo directamente con cada equipo.
- La interfaz gráfica es opcional. Se acepta ejecutar el programa y consultar los resultados desde la terminal de VS Code.
- Se permite utilizar herramientas de Inteligencia Artificial como apoyo para crear, comprender, adaptar y depurar código. El equipo debe comprobar el funcionamiento de lo implementado y explicar las decisiones y modificaciones realizadas.

## 3. Fase 1: planificación en aula

En esta fase, el equipo definirá el proyecto y organizará cómo desarrollará el prototipo. Se puede trabajar en papel, cuaderno o celular; no es necesario programar ni disponer de una laptop.

Cada equipo debe definir:

1. **Problema y propósito:** qué situación desea atender y para qué necesita identificar los objetos.
2. **Cuatro clases:** elegir exactamente cuatro categorías visualmente diferenciables y relacionadas con el problema.
3. **Obtención de imágenes:** decidir si fotografiará objetos reales con un celular o si creará un generador propio.
4. **Plan de imágenes:** indicar cómo obtendrá imágenes diferentes de cada clase y cómo las organizará para entrenamiento y prueba.
5. **Resultado esperado:** explicar qué información espera obtener del clasificador y cómo consultará los resultados.

### Ideas para elegir el proyecto

- **Gestión de residuos en un campus:** identificar botellas plásticas, latas de aluminio, envases de vidrio y papel/cartón.
- **Control de equipos de seguridad:** reconocer cascos, chalecos reflectantes, guantes y botas.
- **Recepción de productos frescos:** clasificar manzanas, plátanos, naranjas y limones.
- **Inventario de herramientas de mantenimiento:** distinguir martillos, destornilladores, alicates y llaves inglesas.
- **Clasificación de envíos:** identificar sobres, cajas pequeñas, cajas grandes y tubos de envío.

Son ideas de referencia. Cada equipo puede proponer otro problema y elegir sus propias cuatro clases.

## 4. Fase 2: desarrollo del prototipo en laboratorio

### 4.1. Obtener las imágenes

Cada equipo elegirá una modalidad:

**A. Fotografías de objetos reales**

- Tomar las fotografías durante el laboratorio con un celular.
- Incluir un objeto principal por imagen, completo, enfocado y sin obstrucciones importantes.
- Variar moderadamente el ángulo, la orientación, la distancia o la iluminación.
- Evitar duplicados y procurar que el objeto se distinga del fondo.

**B. Generador propio de imágenes**

- Crear un generador sencillo para las cuatro clases. Se puede desarrollar una página HTML con JavaScript y utilizar un agente de IA como apoyo para construir el código.
- El generador debe permitir obtener y guardar imágenes diferentes de cada clase, modificando atributos como posición, tamaño, orientación o apariencia.
- Las clases deben diferenciarse por su forma o estructura, no solamente por el color.
- Las imágenes no deben incluir el nombre de la clase ni etiquetas que revelen la respuesta.

No se proporcionará un generador común: cada equipo debe crear el suyo si elige esta modalidad.

### 4.2. Cantidad y organización del dataset

Se requieren **al menos 6 imágenes diferentes por clase**: 24 imágenes en total como mínimo. Se pueden obtener más.

Para el mínimo solicitado, separar cada clase en:
- **4 imágenes para entrenamiento**.
- **2 imágenes para prueba**.

Las imágenes de prueba deben ser distintas de las utilizadas para entrenar. No utilizar duplicados ni variaciones casi idénticas de una misma imagen en ambos conjuntos.

Organizar las imágenes por clase y partición. Por ejemplo:

```text
dataset/
├── train/
│   ├── clase_1/
│   ├── clase_2/
│   ├── clase_3/
│   └── clase_4/
└── test/
    ├── clase_1/
    ├── clase_2/
    ├── clase_3/
    └── clase_4/
```

Los nombres de las carpetas funcionarán como etiquetas. Mantener las mismas cuatro clases durante el entrenamiento y la prueba.

### 4.3. Procesamiento y entrenamiento del modelo

El equipo implementará un flujo que:

1. Lea y valide las imágenes con OpenCV.
2. Prepare las imágenes mediante operaciones pertinentes, como redimensionamiento y conversión a escala de grises.
3. Extraiga características y entrene un clasificador con las cuatro clases.
4. Guarde el modelo y lo utilice para clasificar imágenes reservadas para prueba.

Se recomienda **HOG + SVM**, enfoque trabajado en el proyecto de la tienda inteligente. Se puede utilizar otro clasificador si el equipo justifica su elección y demuestra su funcionamiento con las imágenes propias.

### 4.4. Referencia al proyecto trabajado

Se pueden reutilizar y adaptar componentes del proyecto anterior:

| Archivo | Referencia para el equipo |
|---|---|
| `cv-lab/preparar_dataset.py` | Revisar la lectura, validación y organización de imágenes y etiquetas. Está diseñado para una cuadrícula 4×8, por lo que se debe adaptar a imágenes individuales. |
| `cv-lab/entrenar_modelo.py` | Revisar la extracción HOG, el entrenamiento SVM y el cálculo de métricas. Se deben adaptar las clases y la separación de datos. |
| `cv-lab/predecir_anaqueles.py` | Revisar la carga del modelo y la predicción. Se debe adaptar para recibir imágenes individuales en lugar de un anaquel 4×8. |

Estos archivos sirven como referencia y requieren modificaciones para el nuevo proyecto. **Cada equipo debe entrenar un modelo nuevo con sus cuatro clases y sus propias imágenes.**

### 4.5. Prueba y análisis de resultados

Probar el modelo con las imágenes reservadas y mostrar:
- La cantidad de imágenes por clase y su distribución entre entrenamiento y prueba.
- Las predicciones realizadas sobre imágenes de prueba.
- Accuracy y matriz de confusión, cuando la implementación lo permita.
- Una breve interpretación de los resultados y de alguna confusión o limitación observada.

Los resultados corresponden a un prototipo con un dataset pequeño; no garantizan el reconocimiento de cualquier objeto o condición del mundo real.

## 5. Entrega y revisión

Cada equipo entregará un archivo de texto llamado **`enlace_repositorio.txt`**, que contenga el enlace a su repositorio.

El repositorio debe incluir:
- El código fuente del generador propio, si se eligió esa modalidad.
- El código de procesamiento con OpenCV, entrenamiento y predicción.
- El dataset organizado y etiquetado, con sus particiones de entrenamiento y prueba.
- El modelo entrenado y las evidencias de los resultados.

Al finalizar el tiempo de laboratorio, el docente revisará el prototipo con el equipo. Los integrantes deberán ejecutar una prueba, mostrar sus imágenes y explicar las decisiones principales del código y del modelo.

La revisión se realizará utilizando la **rúbrica adjunta en el aula virtual**.
