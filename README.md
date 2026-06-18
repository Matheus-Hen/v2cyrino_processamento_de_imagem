# 🤟 Detector de LIBRAS em Tempo Real

Sistema de visão computacional que reconhece gestos da Língua Brasileira de Sinais
(LIBRAS) pela câmera, interpreta a sequência de gestos ao longo do tempo e a converte
em texto e voz. Projeto desenvolvido para a disciplina **N188 — Processamento Digital
de Imagens**.

> **Aviso de honestidade científica:** este README documenta o projeto incluindo suas
> limitações reais de desempenho. A análise crítica do modelo (seção *Resultados*) é
> parte central do trabalho: mostramos o que funcionou, o que não funcionou e por quê.

---

## 1. Integrantes

<!-- PREENCHER: nomes completos e RAs de todos os integrantes do grupo -->
- Matheus Henrique — <!-- RA -->
- Izak Pinheiro Vasconcelos
- Larissa Campos Cardoso

Participação na coleta de dados: Matheus Henrique (participante principal) e Adriana
(segunda participante, dados reservados para validação).

---

## 2. Tema e tarefa

- **Tema:** Tema 4 — Reconhecimento de gestos / LIBRAS.
- **Tarefa de visão computacional:** classificação de imagens (image classification).
- **Objetivo aplicado:** reconhecer gestos não como símbolos isolados, mas como
  **padrões estáveis ao longo do tempo**, e a partir do gesto reconhecido executar uma
  **ação** — compor palavras/frases e sintetizá-las em voz (acessibilidade /
  comunicação inclusiva).

---

## 3. Arquitetura

O sistema é dividido em três camadas. O modelo roda no Google Colab (que fornece GPU),
exposto à internet via ngrok; um proxy FastAPI local repassa os quadros da câmera; e o
frontend captura a câmera e apresenta o resultado.

```mermaid
flowchart TD
    A["Frontend HTML<br/>Câmera + debounce + voz + histórico"] -->|frame JPEG| B["Backend FastAPI<br/>Proxy local, porta 8000"]
    B -->|POST /predict| C["Túnel ngrok<br/>URL pública temporária"]
    C --> D["FastAPI + YOLO<br/>Google Colab (GPU T4)"]
    D -->|"JSON: gesto + confiança"| A
```

**Por que um proxy local + Colab?** O treino e a inferência exigem GPU, disponível
gratuitamente no Colab. O proxy local resolve questões de CORS e centraliza a URL do
ngrok (que muda a cada sessão) em um único ponto de configuração.

### Pipeline de treino

```mermaid
flowchart TD
    G["Gravação<br/>9 gestos, vídeo"] --> E["Extração de frames<br/>~10 fps via OpenCV"]
    E --> S["Split por PESSOA<br/>treino: Matheus / val: Adriana"]
    S --> T["Treino YOLO classificação<br/>augmentation ajustada p/ gestos"]
    T --> P["best.pt salvo no Drive"]
    P -.->|carregado na inferência| D["FastAPI + YOLO (Colab)"]
```

---

## 4. Modelo

- **Modelo base:** `yolo26n-cls.pt` (variante de **classificação** do YOLO, tamanho
  *nano*). *(O treino inicial usou `yolo11n-cls.pt`; ambos estão na lista de modelos
  recomendados pelo enunciado.)*
- **Justificativa da escolha:**
  - **Classificação** (`-cls`) e não detecção/segmentação porque o gesto ocupa o quadro
    inteiro e o que importa é *qual* gesto está sendo feito, não localizar uma caixa.
  - **Tamanho *nano*** porque o dataset é pequeno e a inferência precisa ser rápida o
    suficiente para a detecção quase em tempo real; um modelo maior só aumentaria o
    overfitting e o custo de GPU sem ganho.
  - YOLO 26/11 são as versões recomendadas pelo enunciado.
- **Decisão importante de treino:** `fliplr=0.0` (espelhamento horizontal **desligado**),
  porque inverter a imagem troca a mão dominante e pode transformar um sinal em outro.

### Classes (`model.names`)

O modelo tem **9 classes**, uma por gesto. A ordem é definida pela ordem alfabética das
subpastas de `train/`:

| Índice | Classe       | Gesto       |
|:------:|--------------|-------------|
| 0      | `amor`       | Amor        |
| 1      | `nao`        | Não         |
| 2      | `nome`       | Nome        |
| 3      | `obrigado`   | Obrigado    |
| 4      | `oi`         | Oi          |
| 5      | `porfavor`   | Por favor   |
| 6      | `sim`        | Sim         |
| 7      | `surdo`      | Surdo       |
| 8      | `tchau`      | Tchau       |

> **Notas técnicas:**
> - As classes são definidas pela estrutura de pastas, não por um `data.yaml`. A API usa
>   sempre `model.names[top1]` para evitar divergência de índice.
> - A linha/coluna `background` que aparece nas matrizes de confusão **não é uma classe do
>   dataset** — é adicionada automaticamente pelo Ultralytics na geração da matriz.
> - **Não há classe de repouso ("sem gesto").** Como consequência, o modelo é obrigado a
>   classificar qualquer quadro como um dos 9 gestos, mesmo quando nenhum gesto está sendo
>   feito. O controle de falsos positivos fica inteiramente a cargo do **filtro de
>   confiança** e do **debounce** no frontend (ver seção 8).

---

## 5. Dataset

- **Origem:** dataset **próprio**, gravado pela equipe (não é base pública).
- **Participantes:** 2 pessoas (Matheus e Adriana), em múltiplas condições de roupa,
  fundo e iluminação.
- **Formato:** vídeos `.MOV`, dos quais foram extraídos quadros a ~10 fps com OpenCV.
- **Classes:** 9 gestos de LIBRAS (sem classe de repouso / "sem gesto").
- **Ferramenta de "anotação":** por ser classificação, o rótulo é a **pasta** em que o
  quadro está; não há anotação de caixas. Estrutura: `train/<classe>/*.jpg` e
  `val/<classe>/*.jpg`.
- **Split — por PESSOA (não por frame):** treino com uma pessoa e validação com a outra,
  **que o modelo nunca vê no treino**. Essa é a forma honesta de medir generalização:
  responde "o modelo funciona com um usuário novo?". Um split aleatório por frame daria
  métricas infladas, porque quadros vizinhos de um mesmo vídeo são quase idênticos
  (vazamento de dados).

### Contagem de imagens por classe

| Classe      | Treino | Validação |
|-------------|:------:|:---------:|
| amor        |   59   |    76     |
| nao         |   65   |    23     |
| nome        |   82   |    77     |
| obrigado    |   78   |   106     |
| oi          |   69   |    50     |
| porfavor    |   61   |    60     |
| sim         |   73   |    52     |
| surdo       |   90   |    92     |
| tchau       |   65   |    61     |
| **Total**   | **642**|  **597**  |

> **Observação relevante para a análise:** o split por pessoa resultou em ~48% dos dados
> no treino e ~52% na validação. Em algumas classes a validação tem até mais imagens que o
> treino (ex.: `obrigado` 78/106, `amor` 59/76), porque a segunda participante gravou
> volume comparável. Isso é discutido na seção 6 como trade-off entre honestidade da
> métrica e volume de treino.

---

## 6. Resultados e análise crítica

O modelo final apresenta **baixa acurácia de generalização**, e esta seção documenta o
diagnóstico das causas — que é parte central do aprendizado do projeto. O treino rodou
por **15 épocas** (interrompido por `patience`), avaliado com **validação por pessoa**
(treino: Matheus / validação: Adriana).

### Métricas finais

| Métrica | Melhor (época) | Final (época 15) |
|---------|:--------------:|:----------------:|
| `train/loss`            | —              | **0,027**  |
| `val/loss`              | 2,18 (ép. 1)   | **3,72**   |
| `accuracy_top1`         | 0,208 (ép. 12) | **0,092**  |
| `accuracy_top5`         | 0,745 (ép. 5)  | **0,605**  |

> Para 9 classes, o acaso é ~11% no top-1. A acurácia top-1 final (**9,2%**) está **no
> nível do chute aleatório** — o modelo não aprendeu a discriminar os gestos em dados de
> uma pessoa nova. O melhor top-1 (20,8%, época 12, onde o `best.pt` foi salvo) ainda é
> muito baixo.

Pela matriz de confusão, classes com **forma de mão estática distinta** (`nome`,
`obrigado`, `porfavor`, `tchau`) têm os melhores acertos, enquanto gestos baseados em
**movimento** (`amor`, `nao`, `sim`, `surdo`, `oi`) ficam próximos de zero.

### Diagnóstico: overfitting por baixa diversidade de dados

A tabela de `results.csv` revela o padrão clássico e inequívoco de **overfitting** — as
perdas de treino e validação caminham em **direções opostas**:

| Época | `train/loss` | `val/loss` |
|:-----:|:------------:|:----------:|
| 1     | 1,920        | 2,180      |
| 5     | 0,142        | 2,573      |
| 10    | 0,042        | 3,275      |
| 15    | 0,027        | 3,722      |

- `train/loss` despenca de 1,92 → 0,027: o modelo **memoriza** o conjunto de treino.
- `val/loss` *sobe* de 2,18 → 3,72: quanto mais ele decora, **pior** generaliza.
- A divergência das curvas é a assinatura de um modelo que decorou em vez de aprender.

**Causa-raiz:** baixa diversidade do dataset — apenas **2 participantes** e quadros
altamente correlacionados extraídos de poucos vídeos. O modelo aprende a aparência
específica das gravações, não o conceito do gesto.

**Agravante de split (trade-off honesto):** o split por pessoa, embora metodologicamente
correto para medir generalização, alocou **642 imagens ao treino e 597 à validação
(~48/52)** — ou seja, quase metade dos dados nunca treina o modelo. É um trade-off
consciente entre *honestidade da métrica* e *volume de treino*; com poucos dados no total,
isso pesa contra o aprendizado.

**Desbalanceamento de classes (fator menor):** no treino, as classes variam de 59 (`amor`)
a 90 (`surdo`) imagens — fator de ~1,5×. Contribui para o viés do modelo pela classe
majoritária, mas é **coadjuvante**, não a causa principal do colapso.

**Fator de fundo (limite de método):** gestos de LIBRAS são **dinâmicos** (definidos pelo
movimento), mas a classificação de **frame estático** vê apenas um instante congelado. Por
isso os gestos de movimento falham mais, enquanto os de forma de mão fixa funcionam
melhor — é o teto conceitual da abordagem por classificação de frame.

### Jornada de depuração (o que tentamos e o que aprendemos)

| Etapa | Sintoma | Causa identificada | Ação |
|-------|---------|--------------------|------|
| v1    | 100% de acurácia "perfeita" | **Vazamento de dados**: split aleatório por frame | Trocado para split **por pessoa** |
| v2    | Colapso na classe `nome` | **Augmentation destrutiva**: `erasing` apagava a mão e `auto_augment` invertia as cores | `erasing=0.0`, `auto_augment=None`, `hsv_h=0.0` |
| v3    | Colapso migrou para `surdo` | Modelo não generaliza: **overfitting** confirmado pelas curvas de loss | Diagnóstico de dataset; próximos passos abaixo |

> As três matrizes de confusão (`/docs`) mostram essa evolução e são evidência do método.

### Prints

<!-- PREENCHER: adicionar as imagens ao repositório em /docs e referenciar -->
- `docs/confusion_matrix_normalized.png` — matriz de confusão normalizada.
- `docs/confusion_matrix.png` — matriz de confusão (contagens absolutas).
- `docs/results.png` — curvas de treino/validação (loss e acurácia).
- `docs/train_batch0.jpg` — exemplo de lote de treino (usado para diagnosticar a
  augmentation destrutiva).

---

## 7. API

Backend em **FastAPI**. O modelo é servido no Colab; o proxy local repassa as imagens.

| Rota       | Método | Entrada                                   | Saída                                                                              |
|------------|:------:|-------------------------------------------|-----------------------------------------------------------------------------------|
| `/`        | GET    | —                                         | `{"status": "ok"}`                                                                 |
| `/predict` | POST   | `multipart/form-data`, campo `file` (JPEG)| `{"detections": [{"class": int, "gesture": str, "confidence": float}]}`            |

**Exemplo de resposta do `/predict`:**

```json
{
  "detections": [
    { "class": 8, "gesture": "tchau", "confidence": 0.81 }
  ]
}
```

> Observação: por ser um modelo de **classificação**, `/predict` sempre retorna **uma**
> detecção (a classe vencedora da softmax). Como **não existe classe de repouso**, o modelo
> sempre devolve algum dos 9 gestos, mesmo sem gesto real — por isso o frontend usa filtro
> de confiança e debounce para decidir o que confirmar.

---

## 8. Frontend

Interface autoral em HTML/CSS/JS (sem framework), com:

- **Câmera ao vivo** via `getUserMedia` (imagem espelhada para uso natural).
- **Detecção automática** (captura periódica) e manual (botão).
- **Filtro de confiança:** descarta predições abaixo de um limiar.
- **Debounce / janela de estabilidade:** um gesto só é *confirmado* após se repetir em N
  capturas consecutivas — é a camada que interpreta o **padrão ao longo do tempo** e
  reduz falsos positivos.
- **Composição de frase:** gestos confirmados formam uma frase em sequência (cada gesto
  só é adicionado uma vez até que outro gesto diferente seja confirmado, evitando
  repetições).
- **Síntese de voz** (Web Speech API, `pt-BR`): a frase é falada — a **ação** exigida
  pelo tema.
- **Histórico** dos últimos gestos reconhecidos.

---

## 9. Tecnologias

- **Linguagem:** Python 3
- **Modelo / treino:** Ultralytics YOLO (`-cls`), PyTorch (via Ultralytics)
- **Visão computacional:** OpenCV
- **Backend:** FastAPI, Uvicorn, httpx
- **Exposição do Colab:** pyngrok / ngrok
- **Ambiente de treino:** Google Colab (GPU T4)
- **Frontend:** HTML, CSS, JavaScript, Web Speech API
- **Versionamento:** Git / GitHub

---

## 10. Como executar

### Pré-requisitos
- Conta no Google Colab e no ngrok (authtoken).
- Python 3 na máquina local.

### Passo a passo
1. **Colab — subir o modelo:** abra o notebook, rode na ordem: `drive.mount` → setup
   (`pip install`) → célula da API → célula do ngrok. Copie a `COLAB_URL` impressa.
2. **Local — proxy:** no `main.py`, atualize `COLAB_URL` com a URL do ngrok. Então:
   ```bash
   pip install -r requirements.txt
   uvicorn main:app --reload --port 8000
   ```
3. **Local — frontend:** sirva a página por HTTP (não abra o arquivo direto):
   ```bash
   python3 -m http.server 5500
   ```
   Acesse `http://localhost:5500` e clique em *Iniciar Câmera*.

> A URL do ngrok muda a cada sessão do Colab — atualize `COLAB_URL` sempre que reiniciar.

---

## 11. Modelo treinado (best.pt)

<!-- PREENCHER: link de compartilhamento do Google Drive para o best.pt -->
Disponível em: `https://drive.google.com/file/d/1YdCzwHFKZ-g1U3yo1ML1biQxkICcIorc/view?usp=drive_link`

---

## 12. Limitações e próximos passos

- **Ampliar diversidade do dataset:** mais participantes (3–5+), mais sessões, mais
  variação de fundo/iluminação/câmera — o caminho direto para combater o overfitting.
- **Gravar na câmera de inferência:** incluir no treino quadros da própria webcam usada na
  demonstração, para reduzir o gap de domínio.
- **Migrar de frame estático para sequência temporal:** extrair *keypoints* da mão com
  MediaPipe Hands e classificar **sequências** de keypoints (modelo temporal, p.ex.
  LSTM/GRU). Isso captura o **movimento** que distingue gestos como "sim" e "tchau" — a
  solução de fundo para o limite atual.
- **Balanceamento de classes** e **remoção de frames de transição** (instantes em que a
  mão está apenas se deslocando) para reduzir ruído de rótulo.

---

