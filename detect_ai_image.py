"""Herramienta CLI para estimar si una imagen ha sido generada por IA.

El script implementa el flujo descrito en la documentación del repositorio:

- Calcula la luminancia con coeficientes Rec. 709.
- Obtiene gradientes espaciales con filtros Sobel.
- Analiza la varianza de los gradientes con PCA.
- Estima una probabilidad heurística de que la imagen provenga de un modelo
  generativo en lugar de una captura real.

Uso básico:
    python detect_ai_image.py --path img/ejemplo.jpg
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np
from sklearn.decomposition import PCA


SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".webp"}


@dataclass
class GradientStats:
    mean: float
    std: float
    median: float


@dataclass
class AnalysisResult:
    path: Path
    luminance_mean: float
    luminance_std: float
    gradient_stats: GradientStats
    pca_ratio: Sequence[float]
    ai_probability: float


def compute_luminance(image_bgr: np.ndarray) -> np.ndarray:
    """Calcula la luminancia siguiendo la recomendación Rec. 709.

    El array de entrada debe ser float32 en rango [0, 1] con canales BGR.
    """

    r = image_bgr[:, :, 2]
    g = image_bgr[:, :, 1]
    b = image_bgr[:, :, 0]
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def compute_gradients(
    luminance: np.ndarray, blur_kernel: int = 3, sobel_kernel: int = 3
) -> tuple[np.ndarray, np.ndarray]:
    """Devuelve gradientes espaciales suaves de la luminancia."""

    if blur_kernel and blur_kernel > 1:
        luminance = cv2.GaussianBlur(luminance, (blur_kernel, blur_kernel), 0)

    gx = cv2.Sobel(luminance, cv2.CV_32F, 1, 0, ksize=sobel_kernel)
    gy = cv2.Sobel(luminance, cv2.CV_32F, 0, 1, ksize=sobel_kernel)
    return gx, gy


def gradient_statistics(gx: np.ndarray, gy: np.ndarray) -> GradientStats:
    gradient_magnitude = np.sqrt(gx ** 2 + gy ** 2)
    return GradientStats(
        mean=float(gradient_magnitude.mean()),
        std=float(gradient_magnitude.std()),
        median=float(np.median(gradient_magnitude)),
    )


def pca_variance_ratio(gx: np.ndarray, gy: np.ndarray) -> Sequence[float]:
    stacked = np.stack((gx.ravel(), gy.ravel()), axis=1)

    # Si la imagen es totalmente plana, evitamos un PCA degenerado.
    if np.allclose(stacked, stacked[0]):
        return (0.5, 0.5)

    pca = PCA(n_components=2)
    pca.fit(stacked)
    ratios = pca.explained_variance_ratio_
    ratios = sorted(ratios, reverse=True)
    return ratios


def estimate_ai_probability(pca_ratio: Sequence[float], stats: GradientStats) -> float:
    """Devuelve una probabilidad heurística de que la imagen sea generada por IA."""

    ratio_diff = abs(pca_ratio[0] - pca_ratio[1])
    ratio_score = 1 - min(ratio_diff / 0.85, 1)  # Ratios equilibrados => mayor probabilidad

    texture_score = 1 - min(stats.std / 0.25, 1)  # Gradientes muy uniformes => mayor probabilidad

    probability = 0.65 * ratio_score + 0.35 * texture_score
    return float(np.clip(probability, 0.0, 1.0))


def analyze_image(path: Path, blur_kernel: int, sobel_kernel: int) -> AnalysisResult:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"No se pudo leer la imagen: {path}")

    image_float = image.astype(np.float32) / 255.0
    luminance = compute_luminance(image_float)
    gx, gy = compute_gradients(luminance, blur_kernel=blur_kernel, sobel_kernel=sobel_kernel)
    stats = gradient_statistics(gx, gy)
    ratios = pca_variance_ratio(gx, gy)
    ai_prob = estimate_ai_probability(ratios, stats)

    return AnalysisResult(
        path=path,
        luminance_mean=float(luminance.mean()),
        luminance_std=float(luminance.std()),
        gradient_stats=stats,
        pca_ratio=ratios,
        ai_probability=ai_prob,
    )


def find_images(target: Path) -> Iterable[Path]:
    if target.is_file():
        yield target
        return

    for extension in sorted(SUPPORTED_EXTENSIONS):
        yield from target.glob(f"**/*{extension}")


def print_result(result: AnalysisResult) -> None:
    print(f"📄 {result.path}")
    print(f"   Luminancia  | media: {result.luminance_mean:.4f}  desviación: {result.luminance_std:.4f}")
    print(
        "   Gradientes  | "
        f"media: {result.gradient_stats.mean:.4f}  "
        f"std: {result.gradient_stats.std:.4f}  "
        f"mediana: {result.gradient_stats.median:.4f}"
    )
    print(
        "   PCA ratios  | "
        f"PC1: {result.pca_ratio[0]:.4f}  PC2: {result.pca_ratio[1]:.4f}  "
        f"Δ: {abs(result.pca_ratio[0]-result.pca_ratio[1]):.4f}"
    )
    print(f"   Prob. IA    | {result.ai_probability * 100:.1f}%")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Detector heurístico de imágenes generadas por IA mediante luminancia y gradientes.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--path",
        "-p",
        type=Path,
        default=Path("img"),
        help="Ruta a una imagen o carpeta a procesar.",
    )
    parser.add_argument(
        "--blur",
        type=int,
        default=3,
        help="Tamaño del kernel gaussiano (impar) antes de los gradientes. Usa 0 para desactivar.",
    )
    parser.add_argument(
        "--sobel-ksize",
        type=int,
        default=3,
        help="Tamaño del kernel Sobel para calcular gradientes.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    target_path: Path = args.path

    if not target_path.exists():
        raise SystemExit(f"La ruta no existe: {target_path}")

    images = list(find_images(target_path))
    if not images:
        raise SystemExit(
            "No se encontraron imágenes en la ruta indicada. "
            f"Extensiones soportadas: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    for image_path in images:
        result = analyze_image(image_path, blur_kernel=args.blur, sobel_kernel=args.sobel_ksize)
        print_result(result)


if __name__ == "__main__":
    main()
