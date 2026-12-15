# NLA-mech-interp

Research code for a mechanistic-interpretability study of **feature universality in medical vision
encoders**. It builds on the bachelor thesis *Probing Feature Universality in Medical Vision Models*
([mechinterp-medical-vision](https://github.com/Bilal-Waraich/mechinterp-medical-vision)). That thesis trained
BatchTopK sparse autoencoders (SAEs) on UMedPT activations of four chest X-ray datasets.

## Direction

This project asks
which cross-dataset and cross-model structure is **real, reproducible and shared**, and whether it can be
stated **in words**. It works at three levels:

1. **Embedding:** similarity of whole representations.
2. **Dictionary:** SAE features and other bases, at the level of single latents and of the subspaces they span.
3. **Words:** text that reconstructs the activation. This starts with a fixed-vocabulary concept decomposition
   and then moves to a natural-language autoencoder (NLA).

Every level is scored against null controls under identical rules: untrained and frozen-decoder SAEs,
PCA and a random-weight copy of each encoder architecture. For the NLA, the null is text that never saw the
activation (labels, metadata and a caption generated from the image).

There are two contributions, worked on in parallel:

- **A. Universality under nulls.** This asks which dictionary features are reproducible across seeds and
  shared across datasets and encoders. It measures them against a cross-seed ceiling and a random-weight
  floor, and adds causal tests inside the encoder.
- **B. A natural-language autoencoder for a medical vision encoder.** It is a verbalizer-reconstructor pair
  on a frozen encoder, built first with a frozen reader (NLA-lite) and then trained jointly at the model size
  the compute allows. B is framed as a measurement: how much of an activation can be verified in words beyond
  what a caption of the image already says.

## Research questions

1. **RQ1 (dictionary).** Which properties separate trained SAEs from nulls in medical vision encoders? How
   reproducible are features across seeds, at the latent and the subspace level? Do trained features have
   causal effects inside the encoder that matched null directions do not?
2. **RQ2 (universality).** Are features shared across encoders on identical images, relative to the
   cross-seed ceiling and the random-weight floor, at the latent and the subspace level? Is what is shared
   clinical content, or dataset and view?
3. **RQ3 (NLA).** Can a verbalizer-reconstructor pair be trained on a frozen medical vision encoder? How
   much of an activation does its text recover beyond a caption of the image, and relative to SAE features
   at a comparable budget? Are its claims correct against labels and boxes? Does joint training add
   information an independent reader can also decode, or a private code?
4. **RQ4 (universality in words).** Do explanations transfer, so that an NLA trained on one dataset or
   encoder reconstructs another? How does that compare with sharing at the feature level (RQ2)?
5. **RQ5 (identifiability, gated pilot).** Can concepts be read from the encoder's own neurons in a way that
   reappears across fits more reliably than SAE latents reappear across seeds? This becomes a result of its
   own only if the pilot passes a test stated in advance.

## Scope

- **Encoders (all frozen):** UMedPT (Swin), RAD-DINO (ViT) and TorchXRayVision (DenseNet). A text-trained
  encoder (BiomedCLIP or CheXzero) is planned as a fourth. Each architecture also has a random-weight copy.
- **Data:** CheXpert, RSNA Pneumonia, SIIM-COVID-19 and TB Shenzhen. The same images are used for every
  encoder, with splits grouped by patient. VinDr-CXR is an extra test set for localisation against
  radiologist boxes.
- **SAEs:** BatchTopK, Matryoshka and ReLU+L1, across seeds, sparsity and dictionary size, with results
  reported per setting.
- **Later steps.** Each runs only after the step it builds on works:
  - cross-stage feature tracing inside UMedPT;
  - one dictionary shared across encoders;
  - causal tests on every encoder;
  - a neuron-level baseline;
  - token-level NLA targets;
  - a larger (LoRA, 4-bit) NLA;
  - an NLA on the language model of a medical vision-language model;
  - other imaging modalities through UMedPT, last.



## Status

Work in progress. Results so far come from the development data and are exploratory until they are
confirmed on the clean harvest.

- **Done:**
  - the Stage 0 re-evaluation of the thesis SAE against nulls;
  - the development study of seed reproducibility (sparsity, dictionary size, training length, data
    amount, three SAE architectures, subspace-level checks);
  - the clean UMedPT harvest of all four datasets, checked for integrity.
- **Next:**
  - the remaining harvest checks and the random-weight floor;
  - SAEs on the clean harvest (WP2b);
  - harvests of the other encoders for the cross-encoder comparison;
  - the text baselines that the NLA work starts from.

## Repository layout

- `src/medinterp/`: library code (data and harvest readers, encoders, dictionaries, evaluation).
- `scripts/`: thin entry points (harvests, SAE sweeps, evaluation, Kaggle run management).
- `configs/`: sweep configurations.
- `tests/`: unit tests (`python -m pytest`).

Compute runs on Kaggle; the laptop only runs the unit tests.

## Licences and data

UMedPT is released by Fraunhofer MEVIS under a non-commercial research licence that does not allow
redistribution. This repository contains no UMedPT weights and nothing computed from them (activations,
SAEs, codes). Obtain the datasets from their original sources and follow their terms of use.
