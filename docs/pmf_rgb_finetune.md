# Fine-tuning RGB do pMF-L/32

Usa o ambiente CUDA com PyTorch e torchvision compatíveis na RTX A6000. Instala as dependências adicionais e mantém dois clones oficiais separados. O ramo `torch` fornece a arquitetura. O ramo `main` fornece as losses percetuais e o checkpoint de treino.

```bash
python -m pip install -r requirements-pmf-rgb.txt
git clone --branch torch https://github.com/Lyy-iiis/pMF.git /caminho/pmf-torch
git clone --branch main https://github.com/Lyy-iiis/pMF.git /caminho/pmf-jax
```

Extrai o [checkpoint oficial pMF-L-32 completo](https://huggingface.co/Lyy0725/pMF/blob/main/pMF-L-32-full.zip). Em `--checkpoint`, indica a pasta que o Flax consegue restaurar ou o checkpoint extraído. O carregador converte estritamente os parâmetros de treino `params.net`, incluindo a head auxiliar v. Usa o mesmo ficheiro de origem para retomar.

```bash
export CUDA_VISIBLE_DEVICES=GPU-UUID
args=(
  --torch-repo /caminho/pmf-torch
  --jax-repo /caminho/pmf-jax
  --checkpoint /caminho/checkpoint-extraido
  --dataset /caminho/rf100-bi3q3
  --output outputs/pmf_l32_rgb
  --microbatch 1
)
python -u -m rae_experiment.training.finetune_pmf_rgb "${args[@]}" --preflight
# Após confirmar que o preflight passou:
python -u -m rae_experiment.training.finetune_pmf_rgb "${args[@]}" --train
# Para retomar a partir de uma época concluída, acrescenta --resume outputs/pmf_l32_rgb/epoch_010.pt.
```

O preflight compara as duas heads antes e depois da inserção do LoRA, verifica os gradientes num batch efetivo e testa o JVP por diferenças finitas depois de um update. Regista os picos de VRAM reservada e alocada em `preflight.json`. Após o preflight, o treino começa novamente com os adapters inicializados.

O treino usa FP32, LoRA com rank e alpha 32 nas projeções de atenção e nas MLPs das três pilhas Transformer, AdamW com LR 1e-4 e EMA 0,999 dos adapters. O batch efetivo é 16, com um último batch parcial por época para incluir todas as imagens. O dataset mantém 840 imagens em `train`, 304 em `valid` e 105 em `test`. O treino e a geração usam o índice ImageNet 821, com o dropout de classe original durante o cálculo da loss. O port Torch reproduz as equações e os hiperparâmetros MeanFlow do L/32. A implementação percetual oficial de LPIPS e ConvNeXt corre em JAX CPU e devolve o gradiente ao pMF Torch. Esta opção tem custo de CPU e transferência.

Cada época concluída escreve um JSON de validação e um checkpoint com adapters online, EMA e AdamW. A grelha RGB é produzida de cinco em cinco épocas. Nas épocas 0, 10, 20, 30, 40 e 50, as métricas usam 1.000 gerações EMA, seeds fixas e as 304 imagens reais do `valid` como referência de FID, KID e FD-DINOv2. IS usa as imagens geradas. FD-DINOv2 usa a distância de Fréchet sobre embeddings CLS do DINOv2-base. O split `test` fica reservado.
