"""Detecção e classificação de pólipos em colonoscopia.

Dois cenários independentes, um subpacote cada:

  - `deteccao`: uma classe, "tem pólipo e onde". Existe imagem negativa (mucosa
    normal), logo existe falso positivo a medir.
  - `classificacao`: dois tipos de lesão. Não existe imagem negativa; toda
    imagem tem pólipo e a pergunta é de que tipo.

O que fica neste nível é o que serve aos dois e não deve ser duplicado:

  - `comum`: leitura dos splits, métricas, filtro de área, split por grupo de
    quase-duplicatas e a augmentation. A augmentation é compartilhada de
    propósito: os modelos só são comparáveis se virem a mesma.
  - `treinar_yolo`: o mesmo treino serve os dois cenários, porque quem define se
    há uma ou duas classes é o `names:` do `data.yaml`.
  - `inferir`: valida os três modelos pelo mesmo código de medição. Se a medição
    fosse duplicada por modelo, uma diferença de resultado poderia vir da
    medição, não do modelo.
"""
