"""Cenario de classificacao: dois tipos de lesao, sem imagem negativa.

  - `dados`: BKAI-IGH NeoPolyp -> splits, mascara como rotulo por pixel 0/1/2
  - `modelo`: U-Net com encoder ResNet34 pre-treinado
  - `treinar`: treino dessa rede, com o criterio Dice macro
  - `pseudo_mascaras`: caixa -> mascara via SAM, para dataset que so tem caixa

O YOLO deste cenario usa `src.treinar_yolo` com duas classes no `data.yaml`.
"""
