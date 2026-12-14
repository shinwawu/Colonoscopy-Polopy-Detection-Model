"""Leitura de dados, metricas e utilidades usadas pelos dois cenarios.

Dois cenarios compartilham este arquivo:

- deteccao: uma classe, "tem polipo ou nao". A mascara e binaria e existe
imagem negativa (mucosa normal, sem lesao), onde o que se mede e falso
    positivo.
- classificacao: dois tipos de lesao. A mascara e um mapa de rotulos por
pixel com 0 = fundo, 1 = nao neoplasico, 2 = neoplasico, e nao existe
imagem negativa: toda imagem tem lesao e a pergunta e de que tipo.

A resposta por imagem, nos dois casos, sai da mascara - nao de uma cabeca de
classificacao separada.
"""
from pathlib import Path

import cv2
import numpy as np

FUNDO, NAO_NEOPLASICO, NEOPLASICO = 0, 1, 2
NOMES_CLASSE = {NAO_NEOPLASICO: "nao_neoplasico", NEOPLASICO: "neoplasico"}
EXTENSOES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

# normalizacao do ImageNet. Vale para os dois modelos: a U-Net do zero porque e
# uma escala razoavel qualquer, e a de encoder ResNet porque e exatamente a que
# os pesos pre-treinados esperam.
MEDIA = np.array([0.485, 0.456, 0.406], np.float32)
DESVIO = np.array([0.229, 0.224, 0.225], np.float32)

# funcao para definir o dispositivo de execucao do PyTorch, com suporte a CPU e GPU
def dispositivo(valor="auto"):
    import torch

    if valor == "auto":
        valor = "cuda:0" if torch.cuda.is_available() else "cpu"
    if str(valor).isdigit():
        valor = f"cuda:{valor}"
    d = torch.device(valor)
    if d.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA indisponivel; use --device cpu")
    return d

# leitura de imagem com cv2, com checagem de erro. Retorna None se a imagem nao for legivel.
def ler_imagem(arquivo):
    img = cv2.imread(str(arquivo))
    if img is None:
        raise ValueError(f"Imagem ilegivel: {arquivo}")
    return img

# lista de imagens em uma pasta, com extensoes conhecidas, ordenadas por nome
def imagens_de(pasta):
    return sorted(p for p in Path(pasta).rglob("*")
                  if p.is_file() and p.suffix.lower() in EXTENSOES)

# normalizacao de imagem BGR para tensor CHW, com redimensionamento e normalizacao
def normaliza(bgr, imgsz):
    """BGR -> tensor CHW normalizado, no tamanho de entrada da rede."""
    import torch

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (imgsz, imgsz), interpolation=cv2.INTER_LINEAR)
    x = (rgb.astype(np.float32) / 255.0 - MEDIA) / DESVIO
    return torch.from_numpy(np.ascontiguousarray(x)).permute(2, 0, 1)


def carregar_casos(dados, split, multiclasse=False):
    """Le um split preparado: imagem, mascara e se tem lesao.

    O rotulo YOLO vazio e o que confirma um negativo. Ausencia de mascara, por
    si so, nao vira negativo: seria transformar dado faltante em anotacao.
    """
    dados = Path(dados)
    pasta_mascaras = dados / ("masks_multiclasse" if multiclasse else "masks_binary")
    casos = []
    for img in imagens_de(dados / "images" / split):
        rotulo = dados / "labels" / split / f"{img.stem}.txt"
        if not rotulo.is_file():
            raise FileNotFoundError(f"Rotulo ausente: {rotulo}. Prepare os dados antes.")
        positivo = bool(rotulo.read_text(encoding="utf-8").strip())
        mascara = pasta_mascaras / f"{img.stem}.png"
        if positivo and not mascara.is_file():
            raise FileNotFoundError(f"Mascara de um positivo ausente: {mascara}")
        casos.append({"imagem": str(img), "mascara": str(mascara) if positivo else None,
                      "presenca": int(positivo)})
    if not casos:
        raise ValueError(f"Nenhuma imagem em {dados / 'images' / split}")
    return casos

# leitura da mascara de referencia, com redimensionamento se necessario. Retorna uma matriz de zeros se a mascara for ausente.
def ler_alvo(caso, formato):
    """A mascara de referencia no formato da imagem; zeros quando e negativo."""
    if not caso["mascara"]:
        return np.zeros(formato, np.uint8)
    m = cv2.imread(caso["mascara"], cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise ValueError(f"Mascara ilegivel: {caso['mascara']}")
    if m.shape != formato:
        m = cv2.resize(m, (formato[1], formato[0]), interpolation=cv2.INTER_NEAREST)
    return m

# apaga blobs menores que uma area minima, classe por classe. Retorna a mascara filtrada.
def filtrar_area(mascara, area_minima, classes=(1,)):
    if area_minima < 0:
        raise ValueError("area_minima nao pode ser negativa")
    m = mascara.astype(np.uint8)
    if not area_minima:
        return m
    saida = m.copy()
    for classe in classes:
        binaria = (m == classe).astype(np.uint8)
        if not binaria.any():
            continue
        n, rot, stats, _ = cv2.connectedComponentsWithStats(binaria, connectivity=8)
        for k in range(1, n):
            if stats[k, cv2.CC_STAT_AREA] < area_minima:
                saida[rot == k] = FUNDO
    return saida


def dice_iou(pred, alvo):
    """Dice e IoU de duas mascaras booleanas, None quando o alvo e vazio.

    Nao se mede Dice onde nao ha lesao anotada, porque o modelo pode marcar qualquer coisa e ainda assim acertar o alvo.
    """
    p, a = pred.astype(bool), alvo.astype(bool)
    if not a.any():
        return None, None
    inter = int(np.count_nonzero(p & a))
    soma = int(np.count_nonzero(p)) + int(np.count_nonzero(a))
    uniao = int(np.count_nonzero(p | a))
    return (2 * inter / soma if soma else 0.0), (inter / uniao if uniao else 0.0)


def classe_dominante(mascara):
    """A classe de lesao com mais pixels, ou None se o mapa nao tem lesao."""
    contagem = {c: int(np.count_nonzero(mascara == c)) for c in NOMES_CLASSE}
    melhor = max(contagem, key=contagem.get)
    return NOMES_CLASSE[melhor] if contagem[melhor] else None


def resumir_deteccao(linhas):
    """Deteccao por imagem e segmentacao dos positivos, num dicionario."""
    dice = [l["dice"] for l in linhas if l["dice"] is not None]
    iou = [l["iou"] for l in linhas if l["iou"] is not None]
    pos = [l for l in linhas if l["presenca"]]
    neg = [l for l in linhas if not l["presenca"]]
    fp = sum(l["detectou"] for l in neg)
    return {"n_imagens": len(linhas), "n_positivos": len(pos), "n_negativos": len(neg),
            "dice": float(np.mean(dice)) if dice else None,
            "dice_mediana": float(np.median(dice)) if dice else None,
            "iou": float(np.mean(iou)) if iou else None,
            "falhas_dice_abaixo_0.5": sum(d < 0.5 for d in dice),
            "sensibilidade": sum(l["detectou"] for l in pos) / len(pos) if pos else None,
            # fp_fundos: fracao dos frames de mucosa normal em que o modelo
            # marcou algo. E o pior modo de falha deste modelo e entra no
            # criterio de selecao de checkpoint.
            "fp_fundos": fp / len(neg) if neg else None, "n_fundos": len(neg)}


def resumir_classificacao(linhas):
    """Dice/IoU por classe, Dice macro e matriz de confusao do tipo de lesao.

    O Dice macro e a media das duas classes, e e ele que seleciona checkpoint:
    a media sobre pixels deixaria a classe neoplasica, mais frequente e maior em
    area, decidir sozinha o que e um bom modelo.
    """
    resumo = {"n_imagens": len(linhas)}
    macro_d, macro_i = [], []
    for nome in NOMES_CLASSE.values():
        d = [l[f"dice_{nome}"] for l in linhas if l[f"dice_{nome}"] is not None]
        i = [l[f"iou_{nome}"] for l in linhas if l[f"iou_{nome}"] is not None]
        resumo[f"n_{nome}"] = len(d)
        resumo[f"dice_{nome}"] = float(np.mean(d)) if d else None
        resumo[f"iou_{nome}"] = float(np.mean(i)) if i else None
        if d:
            macro_d.append(float(np.mean(d)))
            macro_i.append(float(np.mean(i)))
    resumo["dice_macro"] = float(np.mean(macro_d)) if macro_d else None
    resumo["iou_macro"] = float(np.mean(macro_i)) if macro_i else None
    # a matriz so considera imagens de classe unica: numa imagem com as duas
    # classes nao existe uma resposta certa unica para "que tipo e"
    nomes = list(NOMES_CLASSE.values())
    puras = [l for l in linhas
             if l["px_alvo_nao_neoplasico"] == 0 or l["px_alvo_neoplasico"] == 0]
    matriz = {v: {p: 0 for p in nomes + ["nada"]} for v in nomes}
    for l in puras:
        if l["classe_alvo"] is not None:
            matriz[l["classe_alvo"]][l["classe_prevista"] or "nada"] += 1
    acertos = sum(matriz[n][n] for n in nomes)
    resumo["n_classe_unica"] = len(puras)
    resumo["acuracia_classe"] = acertos / len(puras) if puras else None
    resumo["matriz_classe"] = matriz
    return resumo


def metricas_classificacao(pred, alvo):
    """Uma linha por imagem: Dice/IoU de cada classe e a classe dominante."""
    linha = {}
    for classe, nome in NOMES_CLASSE.items():
        d, i = dice_iou(pred == classe, alvo == classe)
        linha[f"dice_{nome}"], linha[f"iou_{nome}"] = d, i
        linha[f"px_previsto_{nome}"] = int(np.count_nonzero(pred == classe))
        linha[f"px_alvo_{nome}"] = int(np.count_nonzero(alvo == classe))
    linha["classe_alvo"] = classe_dominante(alvo)
    linha["classe_prevista"] = classe_dominante(pred)
    return linha


def aumenta(img, msk, rng):
    # data augmentation: flip horizontal, flip vertical, rotation
    if rng.random() < 0.5:
        img, msk = img[:, ::-1], msk[:, ::-1]
    if rng.random() < 0.5:
        img, msk = img[::-1], msk[::-1]
    h, w = msk.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-15, 15), 1.0)
    img = cv2.warpAffine(np.ascontiguousarray(img), m, (w, h), flags=cv2.INTER_LINEAR)
    # INTER_NEAREST na mascara: interpolar criaria rotulo intermediario inexistente
    msk = cv2.warpAffine(np.ascontiguousarray(msk), m, (w, h), flags=cv2.INTER_NEAREST)
    return img, msk


def semeia_worker(_):
    # garante que cada worker do PyTorch DataLoader tenha uma semente diferente, mas reproduzivel. Necessario porque o PyTorch nao propaga a semente do processo pai para os workers.
    import random

    import torch

    s = torch.initial_seed() % 2**31
    np.random.seed(s)
    random.seed(s)


def agrupar_quase_duplicatas(arquivos, limiar=0.90, lado=128):
    # agrupa imagens quase-duplicatas, usando a correlacao de cosseno entre vetores de pixels redimensionados. Retorna uma lista de listas de arquivos.
    
    if not arquivos:
        return []
    v = np.empty((len(arquivos), lado * lado), np.float32)
    for i, f in enumerate(arquivos):
        g = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
        if g is None:
            raise ValueError(f"Imagem ilegivel: {f}")
        v[i] = cv2.resize(g, (lado, lado)).astype(np.float32).ravel()
    v -= v.mean(1, keepdims=True)
    v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-9

    pai = list(range(len(arquivos)))

    def find(x):
        while pai[x] != x:
            pai[x] = pai[pai[x]]
            x = pai[x]
        return x

    def unir(i, j):
        a, b = find(i), find(j)
        if a != b:
            pai[a] = b

    bloco = 1000
    for a in range(0, len(arquivos), bloco):
        c = v[a:a + bloco] @ v.T
        for li, lj in zip(*np.where(c > limiar)):
            i, j = a + int(li), int(lj)
            if i < j:
                unir(i, j)
    grupos = {}
    for i, f in enumerate(arquivos):
        grupos.setdefault(find(i), []).append(f)
    return list(grupos.values())


def split_por_grupo(arquivos, rng, fracoes=(0.8, 0.1, 0.1), limiar=0.90):
    # realiza o split de treino/validacao/teste, agrupando imagens quase-duplicatas para que fiquem no mesmo split. Retorna um dicionario com listas de arquivos.
    grupos = agrupar_quase_duplicatas(arquivos, limiar)
    rng.shuffle(grupos)
    cotas = dict(zip(("train", "val", "test"), fracoes))
    saida = {k: [] for k in cotas}
    alocado = {k: 0 for k in cotas}
    n = len(arquivos)
    # os grupos maiores primeiro: sobra menos desequilibrio para o fim
    for grupo in sorted(grupos, key=len, reverse=True):
        alvo = max(cotas, key=lambda k: cotas[k] * n - alocado[k])
        saida[alvo].extend(grupo)
        alocado[alvo] += len(grupo)
    print(f"{n} imagens em {len(grupos)} grupos -> "
          + "  ".join(f"{k}={len(v)}" for k, v in saida.items()), flush=True)
    return saida
