# Detecção e classificação de danos em pavimentos

Projeto de Visão Computacional que investiga a identificação de danos em pavimentos rodoviários utilizando duas abordagens:

1. **Visão computacional clássica**, implementada com OpenCV;
2. **Inteligência artificial**, utilizando uma rede neural convolucional U-Net para segmentação semântica.

O projeto utiliza o dataset **RDD2022 (Road Damage Dataset 2022)**. Os programas processam imagens individuais de estradas; não dependem de pares de fotografias de antes/depois.

## Links do projeto

- **Repositório GitHub:** https://github.com/Arthur-Schmoeller/Visao_Computacional_022026
- **Dataset RDD2022 (Figshare):** https://figshare.com/articles/dataset/RDD2022_-_The_multi-national_Road_Damage_Dataset_released_through_CRDDC_2022/21431547
- **Apresentação Google Slides:** https://docs.google.com/presentation/d/1WbMGmtebi1etR3lxgTbiRofVW8tFTt3C/edit?usp=sharing&ouid=114327197751720777389&rtpof=true&sd=true
- **Vídeo (playlist do YouTube):** https://youtube.com/playlist?list=PLbW2fDQb2s90&si=u22o4TzqSTH7bY7S

## 1. Dataset utilizado

O projeto utiliza o **RDD2022**, publicado no Figshare como parte do *Crowdsensing-based Road Damage Detection Challenge (CRDDC'2022)*. O conjunto contém 47.420 imagens de vias coletadas em seis países e mais de 55 mil ocorrências anotadas de danos.

O dataset considera quatro categorias principais:

| Código | Tipo de dano |
|---|---|
| `D00` | Trinca longitudinal (*longitudinal crack*) |
| `D10` | Trinca transversal (*transverse crack*) |
| `D20` | Trinca tipo couro de jacaré (*alligator crack*) |
| `D40` | Buraco (*pothole*) |

Embora sejam seis países, o pacote contém **sete arquivos ZIP por conjunto**: a China está dividida em duas coleções, `China_Drone` e `China_MotorBike`.

### 1.1 Download

1. Acesse a página do [RDD2022 no Figshare](https://figshare.com/articles/dataset/RDD2022_-_The_multi-national_Road_Damage_Dataset_released_through_CRDDC_2022/21431547).
2. Baixe o arquivo ZIP disponibilizado na página.
3. Extraia esse primeiro ZIP. Ele contém arquivos auxiliares (`Directory_Structure_CRDDC_RDD2022.txt`, `File_List_CRDDC_RDD2022.txt` e `label_map.pbtxt`) e o arquivo principal `RDD2022_released_through_CRDDC2022.zip`.
4. **Extraia também `RDD2022_released_through_CRDDC2022.zip`.** Essa segunda extração disponibiliza os sete ZIPs individuais dos conjuntos.
5. **Extraia cada um dos sete ZIPs individuais em sua própria pasta.** Não extraia todos os sete arquivos no mesmo diretório, pois a separação por conjunto facilita a execução e a organização dos resultados.

### 1.2 Estrutura recomendada após a extração

A partir da pasta raiz do repositório, organize o dataset desta forma:

```text
Visao_Computacional_022026/
├── AI/
├── classical/
├── RDD2022/
│   ├── China_Drone/
│   ├── China_MotorBike/
│   ├── Czech/
│   ├── India/
│   ├── Japan/
│   ├── Norway/
│   └── United_States/
└── README.md
```

Dentro de cada pasta de conjunto, o ZIP pode criar um ou mais níveis adicionais de diretórios. Isso é permitido: os programas procuram as imagens e os XMLs recursivamente. Preserve a estrutura relativa criada pela extração e não separe manualmente as imagens de seus XMLs.

### 1.3 Extração pelo terminal Linux

Os comandos abaixo pressupõem que você está na raiz do repositório. Ajuste o caminho do primeiro ZIP para o local onde o navegador salvou o download.

Instale o extrator, caso necessário:

```bash
sudo apt update
sudo apt install unzip
```

Crie uma pasta para os arquivos intermediários e outra para os dados extraídos:

```bash
mkdir -p RDD2022_download
mkdir -p RDD2022/pacotes
```

Extraia o ZIP baixado do Figshare (substitua o caminho pelo nome real do arquivo):

```bash
unzip "/caminho/para/arquivo_baixado_do_figshare.zip" -d RDD2022_download
```

Localize e extraia o ZIP principal que estava dentro do primeiro pacote. O comando abaixo procura o arquivo mesmo que o primeiro ZIP tenha criado uma subpasta:

```bash
arquivo_principal="$(find RDD2022_download -type f \
    -name 'RDD2022_released_through_CRDDC2022.zip' -print -quit)"

if [ -z "$arquivo_principal" ]; then
    echo "Não encontrei RDD2022_released_through_CRDDC2022.zip em RDD2022_download"
    exit 1
fi

unzip "$arquivo_principal" -d RDD2022/pacotes
```

Agora devem existir sete ZIPs individuais dentro de `RDD2022/pacotes` (possivelmente dentro de uma subpasta). Confira:

```bash
find RDD2022/pacotes -type f -iname '*.zip'
```

Extraia cada conjunto individualmente. O laço abaixo reconhece os nomes oficiais `RDD2022_<conjunto>.zip` e também nomes sem o prefixo `RDD2022_`:

```bash
for conjunto in Japan India Czech Norway United_States China_MotorBike China_Drone; do
    arquivo="$(find RDD2022/pacotes -type f \
        \( -name "RDD2022_${conjunto}.zip" -o -name "${conjunto}.zip" \) \
        -print -quit)"

    if [ -z "$arquivo" ]; then
        echo "[AVISO] ZIP não encontrado para: $conjunto"
        continue
    fi

    echo "Extraindo $arquivo em RDD2022/$conjunto"
    mkdir -p "RDD2022/$conjunto"
    unzip -q "$arquivo" -d "RDD2022/$conjunto"
done
```

Se você já extraiu o ZIP principal e está com os sete ZIPs individuais em outra pasta, coloque-os em `RDD2022/pacotes` ou altere esse caminho no laço acima. Por exemplo, se o arquivo se chama `Norway.zip`, a extração individual também pode ser feita manualmente assim:

```bash
mkdir -p RDD2022/Norway
unzip Norway.zip -d RDD2022/Norway
```

### 1.4 Conferir a extração

Verifique se as pastas de treinamento foram encontradas:

```bash
find RDD2022 -type d -name train
```

Conte as imagens JPG:

```bash
find RDD2022 -type f \( -iname '*.jpg' -o -iname '*.jpeg' \) | wc -l
```

Conte as anotações XML:

```bash
find RDD2022 -type f -iname '*.xml' | wc -l
```

No RDD2022, o conjunto `train` contém imagens e anotações XML no formato Pascal VOC. O conjunto `test` contém imagens sem anotações XML públicas. O pacote `China_Drone` disponibiliza somente dados de treinamento; portanto, não há conjunto `test` equivalente para essa coleção.

## 2. Estrutura do código

```text
Visao_Computacional_022026/
├── AI/
│   ├── rdd2022_semantic_segmentation.py
│   ├── requirements_semantic_segmentation.txt
│   └── resultados_ia/                  # gerado durante a execução
├── classical/
│   ├── rdd2022_classical_cv.py
│   ├── requirements_classical_cv.txt
│   └── .venv/                           # ambiente virtual sugerido
├── RDD2022/                             # dataset extraído; não versionar
├── resultados_classica/                 # resultados gerados
└── README.md
```

Os diretórios de resultados são criados automaticamente pelos programas quando necessário.

## 3. Instalação do ambiente Python

O projeto foi utilizado em Linux. Em distribuições Debian/Ubuntu recentes, o `pip` pode bloquear instalações no Python global por causa do PEP 668. Por isso, instale as dependências em um ambiente virtual.

Na raiz do repositório:

```bash
sudo apt update
sudo apt install python3-full python3-venv unzip
```

Crie o ambiente virtual (faça isso somente uma vez):

```bash
python3 -m venv classical/.venv
```

Ative-o:

```bash
source classical/.venv/bin/activate
```

Atualize o pip e instale as dependências dos dois programas:

```bash
python -m pip install --upgrade pip
python -m pip install -r classical/requirements_classical_cv.txt
python -m pip install -r AI/requirements_semantic_segmentation.txt
```

Dependências principais:

- **Abordagem clássica:** NumPy, OpenCV e psutil.
- **Abordagem com IA:** NumPy, OpenCV, psutil e PyTorch.

Sempre ative o ambiente virtual antes de executar os scripts. Se o ambiente já existir, não é necessário criá-lo novamente. Para sair dele, use `deactivate`.

> Não utilize `pip install --break-system-packages` para instalar essas bibliotecas no Python global. O ambiente virtual evita conflitos com os pacotes do sistema.

### 3.1 Verificar o PyTorch e a GPU

Com o ambiente virtual ativado:

```bash
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA disponível:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'Não disponível')"
```

O parâmetro `--device auto` seleciona CUDA quando disponível; caso contrário, utiliza CPU. Para usar explicitamente a CPU, informe `--device cpu`.

## 4. Abordagem 1 — Visão computacional clássica

### 4.1 Como funciona

O programa `classical/rdd2022_classical_cv.py` utiliza técnicas tradicionais de processamento de imagens, sem rede neural. O fluxo principal é:

1. Leitura da imagem e conversão para escala de cinza;
2. Filtro Gaussiano para redução de ruído;
3. Operação morfológica black-hat em múltiplas escalas para realçar regiões escuras em relação à vizinhança;
4. Thresholding pelo método de Otsu;
5. Fechamento morfológico;
6. Detecção de contornos;
7. Filtragem por área e remoção de candidatos sobrepostos (NMS);
8. Geração das regiões candidatas a danos.

**Limitação:** o código atual propõe/localiza regiões suspeitas, mas não classifica cada região como `D00`, `D10`, `D20` ou `D40`. A avaliação com os XMLs é classe-agnóstica: verifica se uma região candidata coincide com alguma anotação, sem avaliar a classe prevista.

### 4.2 Teste inicial com 200 imagens da Índia

Na raiz do repositório, com o ambiente virtual ativado:

```bash
python classical/rdd2022_classical_cv.py \
    --dataset "$PWD/RDD2022/India" \
    --output "$PWD/resultados_classica/India" \
    --split train \
    --limit 200 \
    --save-masks
```

O comando processa até 200 imagens do conjunto `train` da Índia. As anotações XML correspondentes são usadas para calcular as métricas de avaliação.

### 4.3 Processar todo o conjunto de treinamento de um país

Remova `--limit 200` para processar todas as imagens encontradas:

```bash
python classical/rdd2022_classical_cv.py \
    --dataset "$PWD/RDD2022/India" \
    --output "$PWD/resultados_classica/India_completo" \
    --split train \
    --save-masks
```

Para processar outro conjunto, troque `India` pelo nome da pasta correspondente (`Japan`, `Norway`, `Czech`, `United_States`, `China_MotorBike` ou `China_Drone`).

### 4.4 Processar os sete conjuntos em sequência

O laço a seguir executa o programa uma vez para cada pasta e mantém os resultados separados:

```bash
for conjunto in China_Drone China_MotorBike Czech India Japan Norway United_States; do
    echo "===== Processando $conjunto ====="

    python classical/rdd2022_classical_cv.py \
        --dataset "$PWD/RDD2022/$conjunto" \
        --output "$PWD/resultados_classica/$conjunto" \
        --split train \
        --save-masks
done
```

Esse comando processa todos os dados de treinamento encontrados, sem limite de imagens. O conjunto `Norway` é grande e pode exigir bastante espaço e tempo. Para um teste rápido, acrescente `--limit 200` antes de `--save-masks`.

### 4.5 Opções úteis

| Parâmetro | Significado |
|---|---|
| `--dataset` | Pasta raiz do conjunto extraído (obrigatório). |
| `--output` | Diretório de saída. |
| `--split train` | Processa imagens em diretórios `train` (padrão). |
| `--split test` | Processa imagens em diretórios `test`; normalmente não há XML para avaliação. |
| `--split all` | Processa todas as imagens encontradas. |
| `--limit 200` | Limita o processamento a 200 imagens; `0` ou ausência do parâmetro significa sem limite. |
| `--save-masks` | Salva também as máscaras binárias. |
| `--no-save-images` | Não salva imagens com caixas desenhadas. |
| `--threads 1` | Número de threads do OpenCV (padrão: 1). |
| `--iou 0.5` | IoU mínimo para associar detecção e anotação. |

### 4.6 Arquivos de saída da abordagem clássica

Exemplo para a Índia:

```text
resultados_classica/India/
├── metricas_por_imagem.csv
├── resumo.json
├── resumo.txt
├── imagens_resultado/
└── mascaras/
```

- `metricas_por_imagem.csv`: métricas e custo computacional por imagem.
- `resumo.txt` e `resumo.json`: resumo agregado da execução.
- `imagens_resultado/`: imagens com caixas verdes para anotações do dataset e vermelhas para candidatos do algoritmo.
- `mascaras/`: máscaras binárias, quando `--save-masks` é informado.

O resumo registra TP, FP, FN, precisão, recall, F1-score, tempo por imagem, imagens por segundo, tempo de CPU e memória RSS máxima observada. Se o programa for executado sobre `test`, as métricas que dependem de XML não poderão ser calculadas.

## 5. Abordagem 2 — IA com segmentação semântica (U-Net)

### 5.1 Como funciona

O programa `AI/rdd2022_semantic_segmentation.py` implementa uma U-Net em PyTorch. A rede produz uma classe para cada pixel, considerando cinco rótulos: fundo e as quatro categorias de dano (`D00`, `D10`, `D20`, `D40`).

**Limitação importante das anotações:** o RDD2022 fornece caixas delimitadoras Pascal VOC nos XMLs, e não máscaras pixel a pixel. Para treinar a U-Net, o programa converte cada caixa XML em uma pseudo-máscara retangular da classe correspondente. Portanto, a rede aprende com regiões retangulares aproximadas; a mIoU de validação é calculada contra essas pseudo-máscaras e não representa uma comparação com contornos reais desenhados manualmente.

### 5.2 Treinamento rápido de teste

Para verificar se o ambiente e o dataset estão configurados corretamente, execute um treinamento pequeno:

```bash
python AI/rdd2022_semantic_segmentation.py train \
    --dataset "$PWD/RDD2022/India" \
    --output "$PWD/AI/resultados_ia/India_teste" \
    --split train \
    --limit 300 \
    --epochs 2 \
    --img-size 256 \
    --batch-size 2 \
    --device auto
```

### 5.3 Treinamento com mais imagens

Exemplo de treinamento maior, começando com uma U-Net inicializada do zero:

```bash
python AI/rdd2022_semantic_segmentation.py train \
    --dataset "$PWD/RDD2022/India" \
    --output "$PWD/AI/resultados_ia/India_final" \
    --split train \
    --limit 3000 \
    --epochs 10 \
    --img-size 256 \
    --batch-size 2 \
    --workers 0 \
    --device auto
```

Os valores são parâmetros de exemplo, não uma garantia de duração ou de qualidade. Ajuste `--batch-size`, `--img-size`, `--workers` e `--limit` de acordo com a memória disponível e o tempo de execução. O conjunto de imagens com XML é dividido internamente em treino e validação usando a proporção definida por `--val-ratio` (padrão: 20% para validação). A seleção limitada utiliza a semente definida por `--seed` (padrão: 42).

### 5.4 Checkpoint e arquivos de treinamento

O melhor checkpoint é salvo automaticamente com base na mIoU de validação contra as pseudo-máscaras. Para o exemplo `India_final`, os arquivos ficam em:

```text
AI/resultados_ia/India_final/
├── checkpoints/
│   └── best_model.pth
├── training_history.csv
└── training_summary.json
```

- `best_model.pth`: pesos da melhor época e metadados necessários para reconstruir a rede.
- `training_history.csv`: loss de treino, loss de validação, mIoU de validação e learning rate por época.
- `training_summary.json`: resumo do melhor checkpoint e da divisão dos dados.

O script não registra o custo de hardware do treinamento. O registro de custo computacional é realizado somente no comando de inferência.

### 5.5 Executar inferência em imagens de teste

Após o treinamento, use o checkpoint salvo para processar imagens que não foram usadas no treinamento. Exemplo com até 200 imagens de teste da Índia:

```bash
python AI/rdd2022_semantic_segmentation.py infer \
    --checkpoint "$PWD/AI/resultados_ia/India_final/checkpoints/best_model.pth" \
    --input "$PWD/RDD2022/India/test" \
    --split all \
    --output "$PWD/AI/resultados_ia/India_final/inferencia" \
    --limit 200 \
    --device auto
```

O parâmetro `--input` pode apontar para uma imagem individual ou para uma pasta. Como o exemplo aponta diretamente para a pasta `test`, usa-se `--split all` para selecionar todas as imagens dentro dela.

### 5.6 Arquivos de saída da inferência

```text
AI/resultados_ia/India_final/inferencia/
├── predictions/
├── predicted_regions.csv
├── inference_resources.csv
└── inference_summary.json
```

- `predictions/`: imagens com a máscara prevista sobreposta à imagem original.
- `predicted_regions.csv`: componentes conectados da máscara, com classe, descrição, coordenadas e área em pixels.
- `inference_resources.csv`: medições por imagem.
- `inference_summary.json`: médias, medianas, P95, mínimos e máximos das medições.

O custo computacional de inferência inclui tempo total por imagem (*end-to-end*), tempo de execução do modelo (*forward*), tempo de CPU do processo, utilização equivalente de CPU, memória RAM RSS e memória GPU quando CUDA está disponível. A utilização equivalente de CPU pode ultrapassar 100% quando mais de um núcleo é usado. A memória RAM registrada é uma amostra antes/depois da inferência, não um pico instantâneo. O aquecimento inicial do modelo não é incluído nas medições.

## 6. Interpretação e comparação dos métodos

Os dois programas não produzem exatamente a mesma saída:

- **Clássico:** propõe regiões candidatas e avalia sua sobreposição com as caixas XML de forma classe-agnóstica. Não classifica os quatro tipos de dano.
- **U-Net:** atribui uma classe por pixel e gera regiões por componentes conectados. A avaliação de validação usa pseudo-máscaras retangulares derivadas das caixas XML.

Para uma comparação experimental mais justa, utilize o mesmo país e imagens de teste equivalentes, mantenha a resolução e as condições de hardware documentadas e informe quais métricas realmente podem ser calculadas. Não compare diretamente a mIoU da U-Net com a precisão/recall/F1 classe-agnósticos do algoritmo clássico: elas medem aspectos diferentes.

Também é importante registrar que o RDD2022 não oferece pares organizados de fotos da mesma via antes e depois do surgimento do dano. As implementações deste repositório analisam cada imagem individualmente.

## 7. Checkpoint e publicação no GitHub

O checkpoint `best_model.pth` é gerado localmente durante o treinamento. Ele não é baixado junto com o código nem é criado antes da primeira execução de treinamento.

Depois de treinar, o arquivo pode ser mantido em `AI/resultados_ia/<experimento>/checkpoints/best_model.pth`. Antes de publicar, verifique o tamanho do arquivo:

```bash
ls -lh AI/resultados_ia/India_final/checkpoints/best_model.pth
```

Datasets extraídos, resultados e ambientes virtuais normalmente não devem ser adicionados ao repositório, pois podem ocupar muito espaço. Um `.gitignore` recomendado é:

```gitignore
# Ambiente virtual
.venv/
classical/.venv/

# Dataset e arquivos compactados
RDD2022/
RDD2022_download/
*.zip

# Resultados experimentais
resultados_classica/
AI/resultados_ia/

# Cache Python
__pycache__/
*.py[cod]
```

Se desejar disponibilizar o checkpoint, publique-o separadamente em uma *GitHub Release* ou use Git LFS quando apropriado. Não remova o checkpoint da pasta local antes de confirmar que o upload foi concluído.

## 8. Solução de problemas

### `externally-managed-environment`

O sistema está bloqueando a instalação global de pacotes Python. Ative o ambiente virtual antes de instalar:

```bash
source classical/.venv/bin/activate
python -m pip install -r classical/requirements_classical_cv.txt
python -m pip install -r AI/requirements_semantic_segmentation.txt
```

### Nenhuma imagem encontrada

Confira se o caminho em `--dataset` ou `--input` está correto e se o ZIP individual do conjunto foi extraído. Para conferir as imagens:

```bash
find RDD2022/India -type f \( -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.png' \) | head
```

### Nenhum XML associado

O cálculo de métricas da abordagem clássica e o treinamento supervisionado da U-Net dependem de XMLs. Confira se o conjunto `train` foi extraído e se as imagens e XMLs foram preservados. O `test` do RDD2022 não fornece XMLs públicos.

### CUDA não disponível

O programa pode continuar utilizando CPU com `--device auto`. Para verificar a disponibilidade de CUDA:

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

### Pouca memória durante o treinamento

Reduza `--batch-size` (por exemplo, para `1`) ou `--img-size` (por exemplo, para `256`). Também é possível reduzir `--limit` para fazer um teste menor.

## 9. Referências

1. **ARYA, Deeksha et al.** RDD2022: A multi-national image dataset for automatic road damage detection. *Geoscience Data Journal*, 2024. DOI: https://doi.org/10.1002/gdj3.260.
2. **RDD2022 — Figshare.** RDD2022 - The multi-national Road Damage Dataset released through CRDDC'2022. https://doi.org/10.6084/m9.figshare.21431547.v1.
3. **CRDDC'2022 — repositório de referência e arquivos por país.** https://github.com/556-wangbiao/rddc.
4. **RoadDamageDetector — descrição do RDD2022, categorias e estrutura dos arquivos.** https://github.com/sekilab/RoadDamageDetector.
5. **PyTorch — documentação oficial.** https://pytorch.org/docs/stable/index.html.
6. **OpenCV — documentação oficial.** https://docs.opencv.org/.

---

Projeto acadêmico desenvolvido para a disciplina de Visão Computacional.
