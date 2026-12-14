"""Cenario de deteccao: uma classe (`polyp`), com imagem negativa.

  - `dados`: Kvasir-SEG + frames de mucosa normal -> splits
  - `modelo`: U-Net treinada do zero
  - `treinar`: treino da U-Net, com o criterio `dice - peso_fp * fp_fundos`

O YOLO deste cenario usa `src.treinar_yolo`, que serve os dois.
"""
