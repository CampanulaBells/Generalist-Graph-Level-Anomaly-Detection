# GenGLAD++: Towards Generalist Graph-Level Anomaly Detection


This repository contains the implementation of the extended version of GenGLAD: Towards Generalist Graph-Level Anomaly Detection, accepted at NeurIPS 2026.


<p align="center">
  <img src="./Architecture.png" width="90%" alt="GenGLAD Architecture">
</p>



GenGLAD explores a generalist framework for graph-level anomaly detection, aiming to learn transferable anomaly detection capability across diverse graph datasets, instead of training an isolated detector from scratch for each dataset.

In GenGLAD++, we introduce two complementary discrepancy measures and a hypergraph-based discrepancy propagation mechanism. Specifically, Structural Discrepancy recovers information about structural feature distributions and garph size that may be lost during graph pooling, while Attribute Discrepancy enables the model to leverage node attributes available in the target domain. We further introduce Hypergraph Discrepancy Propagation (HDP) to stabilize few-shot adaptation by exploiting higher-order relationships among unlabeled target graphs.





## 1. Overview

This repository contains the code for training, finetuning, and evaluating **GenGLAD**.

Please refer to the paper and its appendix for implementation details, hyperparameter settings, and dataset-specific configurations.

## 2. Dependencies

We recommend the following environment:

- Python 3.10
- PyTorch 2.1+
- PyTorch Geometric 2.5+
- NumPy
- SciPy
- scikit-learn

For example:

```bash
pip install numpy scipy scikit-learn
pip install torch torchvision torchaudio
pip install torch-geometric
```
Please install the correct and compartable version of your gpu device, cuda, and torch. 


## 3. Usage


### Inference with Released Checkpoints  (GenGLAD)

We provide frozen checkpoints consisting of the pretrained GenGLAD model and one finetuned mixer for each dataset.

To run inference on all datasets:

```bash
python run.py inference --Method="GenGLAD" --dataset all
```


### Pretrain from scratch and adapt  (GenGLAD)

To pretrain GenGLAD, please download https://drive.google.com/file/d/1oWs_huxHdZF26at5wQEmktVAMbOVnKnU/view?usp=sharing first and put them into the correct folder. 



```bash
python run_pretrain.py --model-dir runs/scratch
python run.py finetune --Method="GenGLAD" --dataset all --model-dir runs/scratch
```



### Adapt the supplied pretrained model  (GenGLAD)

To finetune GenGLAD on a specific dataset, you can specify the corresponding configuration file by changing "--dataset" all to corresponding dataset name.


```bash
python run.py finetune --Method="GenGLAD" --dataset all --pretrained-dir model_pkls/seed0
```

## GenGLAD++ (extended version GenGLAD++)

Inspired by valuable feedbacks from the reviewers, we further propose the extended version GenGLAD++, which further employs the original graph attributes and structural information to boost the adaptation performance. *Manuscript in preparation.*

### Inference with Released Checkpoints (GenGLAD++)

```bash
python run.py inference --Method="GenGLAD++" --dataset all
```

### Pretrain from scratch and adapt (GenGLAD++)


```bash
python run_pretrain.py --model-dir runs/scratch
python run.py finetune --Method="GenGLAD++" --dataset all --model-dir runs/scratch
```


### Adapt the supplied pretrained model (GenGLAD++)

```bash
python run.py finetune --Method="GenGLAD++" --dataset all --pretrained-dir model_pkls/seed0
```


## Citation

If you find our work useful for your research, please consider citing our NeurIPS 2026 paper:

```bibtex
@article{pan2026towards,
  title={Towards Generalist Graph-Level Anomaly Detection},
  author={Pan, Junjun and Liu, Yixin and Zheng, Yu and Li, Fuyi and Liew, Alan Wee-Chung and Pan, Shirui},
  journal={Advances in Neural Information Processing Systems},
  year={2026}
}
```



