import os
import shutil
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parent.parent
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import kagglehub
from skimage import io
from tqdm import tqdm

from cattle_classifier import CattleClassifier


def download_dataset_to_data(dest_dir: Path) -> Path:
    print("Baixando dataset via kagglehub...")
    # O kagglehub baixa para um cache. Vamos copiar para `data/` se já não estiver lá
    cache_path = kagglehub.dataset_download("anandkumarsahu09/cattle-breeds-dataset")
    cache_path = Path(cache_path)
    
    if not dest_dir.exists() or len(list(dest_dir.glob("*"))) == 0:
        print(f"Copiando dataset de {cache_path} para {dest_dir}...")
        dest_dir.mkdir(parents=True, exist_ok=True)
        # Copia todos os conteudos
        for item in cache_path.iterdir():
            dest_item = dest_dir / item.name
            if item.is_dir():
                shutil.copytree(item, dest_item, dirs_exist_ok=True)
            else:
                shutil.copy2(item, dest_item)
    else:
        print(f"Dataset já existe em {dest_dir}")
        
    return dest_dir


def main() -> None:
    proj_root = Path(__file__).resolve().parent.parent.parent
    data_dir = proj_root / "data" / "cattle-breeds-dataset"
    models_dir = proj_root / "models"
    models_dir.mkdir(exist_ok=True)

    dataset_path = download_dataset_to_data(data_dir)
    
    # Kaggle dataset extracts into "Cattle Breeds" subdirectory
    dataset_path = dataset_path / "Cattle Breeds"
    if not dataset_path.exists():
        print(f"Erro: diretório {dataset_path} não encontrado!")
        return

    print("Coletando imagens para treinamento...")
    # Estrutura esperada: data/cattle-breeds-dataset/<raca>/<imagem.jpg>
    # ou algo similar. Vamos iterar sobre os diretorios.
    X_train = []
    y_train = []
    
    clf = CattleClassifier()

    breeds = [d for d in dataset_path.iterdir() if d.is_dir()]
    if not breeds:
        print("Nenhuma pasta de raça encontrada no dataset!")
        return

    # Limitar o numero de imagens por raça para o treino ser rápido (opcional)
    max_images_per_breed = 100

    for breed_dir in tqdm(breeds, desc="Processando raças"):
        breed_name = breed_dir.name
        images = list(breed_dir.glob("*.jpg")) + list(breed_dir.glob("*.png")) + list(breed_dir.glob("*.jpeg"))
        
        for i, img_path in enumerate(images):
            if i >= max_images_per_breed:
                break
            try:
                image = io.imread(img_path)
                if image.ndim == 2:
                    import numpy as np
                    image = np.stack([image] * 3, axis=-1)
                elif image.shape[-1] == 4:
                    image = image[..., :3]
                    
                feats = clf.extract_features(image)
                X_train.append(feats)
                y_train.append(breed_name)
            except Exception as e:
                print(f"Erro ao processar {img_path}: {e}")

    print(f"Extraídas features de {len(X_train)} imagens de {len(breeds)} raças.")
    print("Treinando modelo RandomForest...")
    model_path = models_dir / "cattle_classifier.joblib"
    clf.train(X_train, y_train, model_path=model_path)
    
    print(f"Modelo salvo com sucesso em {model_path}!")


if __name__ == "__main__":
    main()
