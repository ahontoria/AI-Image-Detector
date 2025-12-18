## Detector heurístico de imágenes generadas por IA

Este proyecto implementa un detector sencillo basado en luminancia y gradientes para estimar si una imagen ha sido generada por un modelo de IA o capturada en el mundo real.

### ¿Cómo funciona?

1. **Luminancia (Rec. 709):** la imagen se convierte a luminancia para centrarse en la intensidad de luz. Se usa la combinación `0.2126 R + 0.7152 G + 0.0722 B`.
2. **Gradientes (Sobel):** se calculan los gradientes horizontales y verticales sobre la luminancia, opcionalmente con un suavizado gaussiano previo.
3. **PCA de gradientes:** se obtiene la relación de varianza de los gradientes. Las capturas reales tienden a mostrar un componente dominante, mientras que las imágenes generadas suelen presentar ratios más equilibrados.
4. **Probabilidad heurística:** a partir del equilibrio entre componentes principales y la uniformidad de los gradientes se estima una probabilidad de que la imagen sea artificial. No es un veredicto definitivo, solo un filtro forense inicial.

### Requisitos

```bash
python -m pip install -r requirements.txt
```

### Uso

1. Coloca tus imágenes en el directorio `img/` (puedes usar cualquier ruta si la indicas en los argumentos). Extensiones soportadas: `png`, `jpg`, `jpeg`, `bmp`, `tiff`, `webp`.
2. Ejecuta el script:

```bash
python detect_ai_image.py --path img/
# o una sola imagen
python detect_ai_image.py --path img/ejemplo.jpg
```

Argumentos útiles:

- `--blur`: tamaño del kernel gaussiano antes de calcular gradientes (3 por defecto, usa 0 para desactivar).
- `--sobel-ksize`: tamaño del kernel Sobel (3 por defecto).

### Salida

Para cada imagen se imprimen:

- Media y desviación típica de la luminancia.
- Media, desviación típica y mediana del módulo de los gradientes.
- Ratios de varianza de los dos componentes principales (PCA) de los gradientes.
- Probabilidad heurística de que la imagen sea generada por IA (0–100%).

### Limitaciones

El método es heurístico y puede fallar con compresiones fuertes, reescalados o modelos generativos recientes. Úsalo como señal complementaria, no como prueba concluyente.
