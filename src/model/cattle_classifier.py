from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
from gpu_config import enable_acceleration, gpu_optimize
from skimage import io
from skimage.color import label2rgb
from skimage.segmentation import find_boundaries, slic
from skimage.transform import resize
from sklearn.ensemble import RandomForestClassifier

enable_acceleration()


class CattleClassifier:
    def __init__(
        self,
        n_segments: int = 100,
        compactness: float = 20.0,
    ):
        self.n_segments = n_segments
        self.compactness = compactness
        self.model: dict[str, Any] | None = None

    def segment_image(
        self,
        image_path: str | Path,
        *,
        show: bool = False,
        display_path: str | Path | None = None,
    ) -> dict[str, Any]:
        image_path = Path(image_path)
        image = io.imread(image_path)

        if image.ndim == 2:
            image = np.stack([image] * 3, axis=-1)
        elif image.shape[-1] == 4:
            image = image[..., :3]

        labels = slic(
            image,
            n_segments=self.n_segments,
            compactness=self.compactness,
            start_label=0,
            channel_axis=-1,
        )

        segmentation = {
            "image": image,
            "labels": labels,
            "n_segments": len(np.unique(labels)),
            "image_path": str(image_path),
        }

        if show or display_path:
            return self.display_image(
                segmentation,
                show=show,
                save_path=display_path,
            )

        return segmentation

    def display_image(
        self, segmentation: dict[str, Any], *,
        show: bool = True, save_path: str | Path | None = None,
    ) -> dict[str, Any]:
        image = segmentation["image"]
        labels = segmentation["labels"]
        boundaries = find_boundaries(labels, mode="thick")

        overlay = image.copy()
        overlay[boundaries] = [255, 0, 0]
        colored = label2rgb(labels, image, kind="avg", bg_label=-1)

        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        axes[0].imshow(image)
        axes[0].set_title("Original")
        axes[0].axis("off")

        axes[1].imshow(colored)
        axes[1].set_title(
            f"Superpixels ({segmentation['n_segments']})")
        axes[1].axis("off")

        axes[2].imshow(overlay)
        axes[2].set_title("Contornos")
        axes[2].axis("off")

        fig.tight_layout()

        if save_path is not None:
            fig.savefig(save_path, dpi=120, bbox_inches="tight")

        if show:
            plt.show()
        else:
            plt.close(fig)

        segmentation["display"] = {"overlay": overlay, "colored": colored}

        return segmentation

    def extract_features(self, image: np.ndarray) -> np.ndarray:
        """Extrai features globais da imagem (histograma de cores + resize)."""
        img_resized = resize(image, (64, 64), anti_aliasing=True)
        
        hist_r, _ = np.histogram(img_resized[..., 0], bins=16, range=(0, 1), density=True)
        hist_g, _ = np.histogram(img_resized[..., 1], bins=16, range=(0, 1), density=True)
        hist_b, _ = np.histogram(img_resized[..., 2], bins=16, range=(0, 1), density=True)
        
        img_tiny = resize(image, (32, 32), anti_aliasing=True).flatten()
        return np.concatenate([hist_r, hist_g, hist_b, img_tiny])

    @gpu_optimize
    def train(
        self, X_train: list[np.ndarray], y_train: list[str],
        *, model_path: str | Path | None = "models/cattle_classifier.joblib",
    ) -> dict[str, Any]:
        clf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
        X = np.array(X_train)
        y = np.array(y_train)
        clf.fit(X, y)

        self.model = {
            "classifier": clf,
            "classes": clf.classes_.tolist(),
            "n_features": X.shape[1],
        }

        if model_path is not None:
            return self.export_model(self.model, model_path)

        return self.model

    def predict(self, image_path: str | Path) -> str:
        if self.model is None:
            raise ValueError("Modelo não carregado ou treinado.")
            
        image = io.imread(image_path)
        if image.ndim == 2:
            image = np.stack([image] * 3, axis=-1)
        elif image.shape[-1] == 4:
            image = image[..., :3]
            
        feats = self.extract_features(image)
        pred = self.model["classifier"].predict([feats])[0]
        return str(pred)

    def load_model(self, path: str | Path = "models/cattle_classifier.joblib") -> dict[str, Any]:
        self.model = joblib.load(path)
        return self.model

    def export_model(
        self,
        model: dict[str, Any] | None = None,
        path: str | Path = "models/cattle_classifier.joblib",
    ) -> dict[str, Any]:
        if model is None:
            model = self.model
        if model is None:
            raise ValueError("Nenhum modelo para exportar.")

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, path)

        return {
            "model": model,
            "model_path": path,
            "classes": model["classes"],
        }


def segment_image(
    image_path: str | Path,
    *,
    n_segments: int = 100,
    compactness: float = 20.0,
    **kwargs: Any,
) -> dict[str, Any]:
    return CattleClassifier(
        n_segments=n_segments, compactness=compactness,
    ).segment_image(
        image_path,
        **kwargs,
    )
