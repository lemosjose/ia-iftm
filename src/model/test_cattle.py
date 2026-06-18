"""Smoke test for cattle_classifier pipeline and GPU acceleration."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
from skimage import io

_SRC = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_SRC))
sys.path.insert(0, str(_SRC / "model"))

from cattle_classifier import CattleClassifier, segment_image
from gpu_config import enable_acceleration


def main() -> None:
    backend = enable_acceleration()

    from sklearn.ensemble import RandomForestClassifier
    from sklearnex import is_patched_instance

    patched = is_patched_instance(RandomForestClassifier())
    print(f"backend={backend} rf_patched={patched}")

    image1 = np.random.randint(40, 200, (96, 96, 3), dtype=np.uint8)
    image2 = np.random.randint(100, 255, (96, 96, 3), dtype=np.uint8)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        image_path = tmp_path / "cow.png"
        display_path = tmp_path / "superpixels.png"
        model_path = tmp_path / "model.joblib"

        io.imsave(image_path, image1)

        # Full chain: segment
        result = segment_image(
            image_path,
            show=False,
            display_path=display_path,
        )

        assert display_path.exists()

        # Step-by-step chain via method calls
        clf = CattleClassifier()
        only_seg = clf.segment_image(image_path)
        assert "display" not in only_seg
        
        # Test feature extraction
        feats1 = clf.extract_features(image1)
        feats2 = clf.extract_features(image2)
        assert feats1.ndim == 1
        
        # Test model training
        clf.train([feats1, feats2], ["angus", "hereford"], model_path=model_path)
        assert model_path.exists()
        
        # Test prediction
        pred = clf.predict(image_path)
        assert pred in ["angus", "hereford"]

        print("pipeline ok")


if __name__ == "__main__":
    main()
