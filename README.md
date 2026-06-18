# Projeto Final de Inteligência Artificial: Classificador de Gado

Este é o projeto final para a disciplina de Inteligência Artificial do IFTM. O projeto consiste em um classificador de imagens capaz de identificar raças bovinas utilizando técnicas clássicas de Visão Computacional e Machine Learning (Extração de Features, Histogramas de Cores e Random Forest), além de fornecer uma segmentação interativa via superpixels (SLIC).

O sistema inteiro baixa o dataset automaticamente, treina o modelo localmente e expõe uma interface web moderna para testes.

---

## Pré-requisitos e Ferramentas

O projeto utiliza o **`uv`**, um gerenciador de pacotes e projetos Python extremamente rápido (escrito em Rust), que substitui o `pip` e o `virtualenv`, garantindo que o ambiente seja reprodutível para avaliação.

- **Python 3.13+** instalado.
- **[uv](https://docs.astral.sh/uv/)** instalado na máquina.
  - Para instalar o `uv` (Linux/macOS): `curl -LsSf https://astral.sh/uv/install.sh | sh`
  - Para instalar o `uv` (Windows): `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`

---

## Como Preparar o Ambiente (Instalação)

### Opção A: Usando uv (Recomendado)
Não é necessário criar o ambiente virtual manualmente! O `uv` fará todo o trabalho de forma limpa.

1. Clone ou extraia os arquivos do projeto.
2. Na raiz do projeto, execute o seguinte comando para sincronizar e instalar as dependências (já fixadas no `pyproject.toml` e no `requirements.txt`):

```bash
uv sync
```
*(O `uv` vai criar o ambiente na pasta `.venv` e instalar todas as bibliotecas, como `scikit-learn`, `fastapi`, `kagglehub`, etc).*

### Opção B: Usando venv/pyenv e pip (Tradicional)
Caso não queira utilizar o `uv`, você pode preparar o ambiente com as ferramentas padrão:

1. Clone ou extraia os arquivos do projeto.
2. Crie e ative um ambiente virtual (com `venv` ou `pyenv`):
```bash
python -m venv .venv
source .venv/bin/activate
```
3. Instale as dependências:
```bash
pip install -r requirements.txt
```

---

## Passo 1: Treinamento do Modelo (Kaggle Dataset)

O modelo **precisa ser treinado localmente** antes de a interface ser iniciada. O nosso script automatiza o download do dataset do Kaggle e o treinamento.

Execute o comando de treino:

**Com uv (Recomendado):**
```bash
uv run poe train
```

**Sem uv:**
```bash
python src/model/train.py
```

**O que este script faz:**
1. Conecta-se à API do `kagglehub` e baixa o dataset de raças bovinas (`anandkumarsahu09/cattle-breeds-dataset`).
2. Move e organiza os arquivos localmente na pasta `data/cattle-breeds-dataset/Cattle Breeds/`.
3. Processa até 100 imagens por raça para extrair atributos globais (Histogramas de Cores RGB e versão comprimida da imagem).
4. Treina um classificador global **Random Forest** em cima dessas features (com aceleração automática Intel/CPU via `scikit-learn-intelex`).
5. Salva o modelo treinado em `models/cattle_classifier.joblib`.

---

## Passo 2: Testes Locais e Validação (Smoke Test)

Para o professor avaliar e garantir que a pipeline principal de treinamento e inferência não está quebrada no ambiente local, um conjunto de testes unitários foi disponibilizado.

Execute os testes com:

**Com uv:**
```bash
uv run poe test
```

**Sem uv:**
```bash
python src/model/test_cattle.py
```

Este comando verifica a extração de features, a geração da segmentação SLIC, o treinamento em memória e as predições. Deve retornar `pipeline ok`.

---

## Passo 3: Testando a Interface Web e a API

Com o modelo treinado na etapa 1, inicie a interface de testes com o seguinte comando:

**Com uv:**
```bash
uv run poe web
```

**Sem uv:**
```bash
python src/main.py web
```

- Este comando inicia a API `FastAPI` e **abre automaticamente uma nova aba no seu navegador padrão**.
- Se a página não abrir sozinha, acesse: **[http://localhost:8000](http://localhost:8000)**

### Funcionalidades da Interface:

- **Demonstração Aleatória:** O backend sorteia uma imagem real de gado do dataset baixado, apresenta a imagem original ao lado dos **Superpixels SLIC** (segmentação baseada em cores) e usa o modelo Random Forest treinado para dizer qual a **Raça Real** e qual a **Raça Predita**.
  
  ![Interface do Classificador de Gado](assets/gado.png)
  
  ![Detalhe da Segmentação via Superpixels](assets/superpixels.png)

- **Testar com sua imagem:** Você pode fazer upload de uma imagem qualquer, o servidor a segmentará, extrairá as features e o modelo tentará prever a raça.

- **Aba 31 Minutos:** A interface original de demonstração da técnica de segmentação usando personagens da série "31 Minutos" foi mantida na segunda aba para fins educativos e de validação visual.
  
  ![Segmentação 31 Minutos](assets/31minutos.png)

---

## Estrutura de Arquivos Principal

```text
├── src/
│   ├── api/main.py               # API web (rotas do backend em FastAPI)
│   ├── model/
│   │   ├── cattle_classifier.py  # Lógica do SLIC e do Classificador Random Forest
│   │   ├── train.py              # Script automático (download + treinamento Kaggle)
│   │   └── test_cattle.py        # Validação da pipeline local
│   └── web/index.html            # Interface Frontend (HTML/CSS + Alpine.js)
├── data/                         # Pasta gerada com datasets baixados automaticamente
├── models/                       # Pasta onde o joblib do modelo treinado é salvo
├── pyproject.toml                # Arquivo principal de configuração (UV e Poe)
├── requirements.txt              # Gerado pelo UV (lock de dependências)
└── README.md                     # Instruções do projeto
```

## Comandos Úteis / Tarefas Rápidas (Via Poe)

O projeto usa o executor `poethepoet` embutido no `uv` para atalhos, mas você sempre pode executar diretamente com o Python padrão caso não use o `uv`.

- `uv run poe train` (ou `python src/model/train.py`) - Baixa dataset e treina modelo.
- `uv run poe test` (ou `python src/model/test_cattle.py`) - Roda a verificação de sanidade local.
- `uv run poe api` (ou `python src/api/main.py`) - Roda apenas a API sem abrir o navegador.
- `uv run poe web` (ou `python src/main.py web`) - Roda a API e lança a página local no navegador.
