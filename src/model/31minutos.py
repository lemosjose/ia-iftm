"""Visualização dos personagens de 31 Minutos.

Usado para validar a segmentação utilizando os personagens
da série 31 Minutos, já que não há dataset com labels dos
personagens pra facilitar aqui.

Exibe lado a lado: escala de cinza e superpixels.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from skimage import io
from skimage.color import label2rgb, rgb2gray
from skimage.segmentation import slic

DATASET = (
    Path(__file__).resolve().parent.parent.parent
    / "data" / "31minutos"
)

PERSONAGENS = {
    "Bodoque": DATASET / "bodoque.png",
    "Policarpo": DATASET / "policarpo.png",
    "Túlio": DATASET / "tulio.png",
}


def visualizar(
    caminho: str | Path, *,
    nome: str = "", show: bool = True,
    save_path: str | Path | None = None,
) -> None:
    """Exibe escala de cinza e superpixels lado a lado."""
    image = io.imread(Path(caminho))
    if image.ndim == 2:
        image = np.stack([image] * 3, axis=-1)
    elif image.shape[-1] == 4:
        # Remover canal alpha se presente
        image = image[..., :3]

    cinza = rgb2gray(image)
    labels = slic(
        image, n_segments=100, compactness=20.0,
        start_label=0, channel_axis=-1,
    )
    colored = label2rgb(labels, image, kind="avg")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].imshow(cinza, cmap="gray")
    axes[0].set_title(f"{nome} — Escala de Cinza")
    axes[0].axis("off")

    n_seg = len(np.unique(labels))
    axes[1].imshow(colored)
    axes[1].set_title(
        f"{nome} — Superpixels ({n_seg})")
    axes[1].axis("off")

    fig.tight_layout()

    if save_path is not None:
        fig.savefig(
            save_path, dpi=120, bbox_inches="tight",
        )

    if show:
        plt.show()
    else:
        plt.close(fig)


def visualizar_todos(show: bool = True) -> None:
    """Exibe todos os personagens do dataset."""
    for nome, caminho in PERSONAGENS.items():
        print(f"Visualizando {nome}...")
        visualizar(caminho, nome=nome, show=show)


if __name__ == "__main__":
    visualizar_todos()
