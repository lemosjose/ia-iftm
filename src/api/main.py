"""API do Classificador de Gado — Superpixels SLIC."""
from __future__ import annotations

import base64
import random
import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import joblib  # noqa: E402
from fastapi import (  # noqa: E402
    FastAPI, File, UploadFile,
)
from fastapi.responses import (  # noqa: E402
    FileResponse, JSONResponse,
)

_SRC = str(Path(__file__).resolve().parent.parent)
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from model.cattle_classifier import CattleClassifier  # noqa: E402

# 31minutos não pode ser importado normalmente (nome
# começa com dígito), então importamos via importlib.
import importlib  # noqa: E402
_31m = importlib.import_module("model.31minutos")

app = FastAPI()

_PROJETO = Path(__file__).resolve().parent.parent.parent
_DATA = _PROJETO / "data" / "31minutos"
_WEB = Path(__file__).resolve().parent.parent / "web"
_MODEL = _PROJETO / "models" / "cattle_classifier.joblib"

PERSONAGENS = {
    "Bodoque": _DATA / "bodoque.png",
    "Policarpo": _DATA / "policarpo.png",
    "Túlio": _DATA / "tulio.png",
}

_CATTLE_DATA = _PROJETO / "data" / "cattle-breeds-dataset" / "Cattle Breeds"


def _segmentar_e_plotar(caminho: Path) -> dict:
    """Segmenta e gera o plot como base64."""
    clf = CattleClassifier()
    seg = clf.segment_image(caminho)

    with tempfile.NamedTemporaryFile(
        suffix=".png", delete=False,
    ) as tmp:
        plot_path = Path(tmp.name)

    clf.display_image(
        seg, show=False, save_path=plot_path,
    )

    plot_b64 = base64.b64encode(
        plot_path.read_bytes()
    ).decode()
    plot_path.unlink(missing_ok=True)

    return {
        "n_segments": seg["n_segments"],
        "segmentacao": plot_b64,
    }


@app.get("/")
async def pagina_principal():
    return FileResponse(_WEB / "index.html")


@app.get("/aleatorio")
async def aleatorio():
    """Sorteia uma imagem de gado e retorna segmentação e predição."""
    if not _CATTLE_DATA.exists():
        return JSONResponse(
            content={"erro": "Dataset não encontrado. Treine o modelo primeiro."},
            status_code=404,
        )
        
    racas = [d for d in _CATTLE_DATA.iterdir() if d.is_dir()]
    if not racas:
        return JSONResponse(content={"erro": "Nenhuma raça encontrada"}, status_code=404)
        
    raca_sorteada = random.choice(racas)
    imagens = list(raca_sorteada.glob("*.jpg")) + list(raca_sorteada.glob("*.png"))
    if not imagens:
        return JSONResponse(content={"erro": "Nenhuma imagem encontrada"}, status_code=404)
        
    caminho = random.choice(imagens)

    resultado = _segmentar_e_plotar(caminho)
    resultado["raca_real"] = raca_sorteada.name
    resultado["original"] = base64.b64encode(
        caminho.read_bytes()
    ).decode()
    
    if _MODEL.exists():
        clf = CattleClassifier()
        clf.load_model(_MODEL)
        pred = clf.predict(caminho)
        resultado["raca"] = pred

    return resultado


@app.post("/segmentar")
async def segmentar(file: UploadFile = File(...)):
    """Segmenta uma imagem enviada pelo usuário."""
    try:
        conteudo = await file.read()
        with tempfile.NamedTemporaryFile(
            suffix=".png", delete=False,
        ) as tmp:
            tmp.write(conteudo)
            img_path = Path(tmp.name)

        resultado = _segmentar_e_plotar(img_path)
        resultado["original"] = base64.b64encode(
            conteudo
        ).decode()
        
        if _MODEL.exists():
            clf = CattleClassifier()
            clf.load_model(_MODEL)
            pred = clf.predict(img_path)
            resultado["raca"] = pred
            
        img_path.unlink(missing_ok=True)

        return resultado
    except Exception as e:
        return JSONResponse(
            content={"erro": str(e)},
            status_code=500,
        )


@app.get("/modelo")
async def info_modelo():
    """Retorna informações do modelo treinado."""
    if not _MODEL.exists():
        return JSONResponse(
            content={"erro": "Nenhum modelo treinado"},
            status_code=404,
        )
    modelo = joblib.load(_MODEL)
    return {
        "classes": modelo["classes"],
        "n_features": modelo["n_features"],
    }


@app.get("/saude")
async def saude():
    return {"status": "ok"}


@app.get("/31minutos/personagens")
async def listar_personagens():
    """Lista os personagens disponíveis."""
    return {"personagens": list(_31m.PERSONAGENS.keys())}


@app.get("/31minutos/aleatorio")
async def visualizar_aleatorio():
    """Sorteia personagem e retorna grayscale + superpixels."""
    nome = random.choice(
        list(_31m.PERSONAGENS.keys())
    )
    caminho = _31m.PERSONAGENS[nome]

    with tempfile.NamedTemporaryFile(
        suffix=".png", delete=False,
    ) as tmp:
        plot_path = Path(tmp.name)

    _31m.visualizar(
        caminho, nome=nome,
        show=False, save_path=plot_path,
    )

    plot_b64 = base64.b64encode(
        plot_path.read_bytes()
    ).decode()
    plot_path.unlink(missing_ok=True)

    return {
        "personagem": nome,
        "plot": plot_b64,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
