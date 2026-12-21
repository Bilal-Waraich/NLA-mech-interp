# NLA-mech-interp

Research code for a mechanistic-interpretability study of **medical vision encoders**: which of their features are
**real, reproducible and shared** across seeds, datasets, encoders, layers and imaging modalities, tested against
null controls, and how much of what an encoder represents can be **stated and checked in words**.

The project grew out of the bachelor thesis *Probing Feature Universality in Medical Vision Models*
([mechinterp-medical-vision](https://github.com/Bilal-Waraich/mechinterp-medical-vision)), which trained one sparse
autoencoder (SAE) on one encoder. This study goes well beyond that starting point: more encoders, more data,
reproducibility and null controls throughout, mechanism inside the encoder, and a natural-language autoencoder.

## Three directions

Every result is scored against null controls under identical rules: untrained and frozen-decoder SAEs, PCA, and a
random-weight copy of each encoder architecture. For text, the null is text that never saw the activation (labels,
metadata and a caption generated from the image).

1. **Universality and mechanism under nulls.** Which SAE features, and the subspaces they span, are reproducible
   across seeds and shared across datasets and encoders, measured between a cross-seed ceiling and a random-weight
   floor? What do reproducible subspaces encode? How are features computed inside the encoder (causal tests,
   tracing between layers)? Last, are features shared across imaging modalities inside encoders trained on several?
2. **Words: a natural-language autoencoder (NLA).** A verbalizer-reconstructor pair on a frozen medical vision
   encoder, built first with a frozen reader and then trained jointly. It is framed as a measurement: how much of an
   activation can be verified in words beyond what a caption of the image already says, whether the stated claims
   are true, and whether explanations transfer across datasets and encoders.
3. **The encoders' own units.** Are an encoder's own neurons a usable and reproducible basis, compared with SAE
   latents, measured with the same tests?

## What the finished study answers

The first direction ends with a map of which features of medical vision encoders are real, at every level the
question is asked: whether they survive null dictionaries and a random-weight floor; whether they reappear across
seeds, settings and amounts of training data, as single latents and as subspaces; whether they hold across the four
datasets and across up to seven encoders trained in different ways (supervised, self-supervised, with report text,
general-domain); whether they act causally inside the encoder and can be traced from one stage to the next; and
whether they persist across imaging modalities. The second direction gives a measured answer to how much of an
encoder's activation can be put into words and checked: the share recovered beyond a caption, how often the stated
claims are true against labels and boxes, whether joint training adds information or a private code, and whether
explanations carry over to other datasets and encoders. The third direction says whether an encoder's own neurons
are as good a basis as SAE latents on every one of those measures, and whether concepts read from them are more
stable across fits. Together they say what is shared, how it is computed, and how much of it can be stated in
words, each with a negative result counting as an answer.

## Research questions

1. **RQ1 (dictionary).** Which properties separate trained SAEs from nulls in medical vision encoders? How
   reproducible are features across seeds, at the latent and the subspace level, and what do reproducible
   subspaces encode? Do trained features have causal effects inside the encoder that matched null directions do not?
2. **RQ2 (universality).** Are features shared across encoders on identical images, relative to the cross-seed
   ceiling and the random-weight floor, at the latent and the subspace level? Is what is shared clinical content, or
   dataset and view?
3. **RQ3 (NLA).** How much of an activation does the NLA's text recover beyond a caption of the image, and relative to
   SAE features at a comparable budget? Are its claims correct against labels and boxes? Does joint training add
   information an independent reader can also decode, or a private code?
4. **RQ4 (universality in words).** Do explanations transfer, so that an NLA trained on one dataset or encoder
   reconstructs another? How does that compare with sharing at the feature level?
5. **RQ5 (the encoders' own units).** How do an encoder's own neurons compare with SAE latents on every measure, and
   can concepts be read from them in a way that reappears across fits more reliably than SAE latents across seeds?
6. **RQ6 (cross-modality).** Inside encoders trained on several imaging modalities, are features shared across
   modalities?

## Scope

- **Encoders (all frozen):** UMedPT (Swin), RAD-DINO (ViT), TorchXRayVision (DenseNet), three encoders trained with
  text, BiomedCLIP, MedSigLIP and CheXzero (once its weight terms are clear), and DINOv2, the general-domain model
  RAD-DINO started from. Each architecture also has a random-weight copy. Every comparison runs the same way on
  every encoder.
- **Data:** chest X-rays from CheXpert, RSNA Pneumonia, SIIM-COVID-19 and TB Shenzhen, the same images for every
  encoder, with splits grouped by patient; all evaluation uses these images. More CheXpert images and NIH
  ChestX-ray14 are added for training only. VinDr-CXR and radiologist reading traces (CheXthought) serve as
  localisation references. Other imaging modalities come last, in their own branch.
- **SAEs:** BatchTopK, Matryoshka and ReLU+L1, across seeds, sparsity, dictionary size and amount of training data,
  with results reported per setting. The training recipe follows the reference TopK / BatchTopK implementations
  (no L1 term on codes; auxiliary loss normalised as in the reference code), checked in a dedicated comparison run.
- **Later steps**, each after the step it builds on: cross-layer feature tracing, one dictionary shared across
  encoders, causal tests on every encoder, token-level NLA targets, a larger (LoRA, 4-bit) NLA, an NLA on the
  language model of a medical vision-language model, and other imaging modalities.

## Status

Work in progress. Results so far come from development data and are exploratory until they are confirmed on the
clean harvest.

- **Done:**
  - a re-evaluation of the starting SAE against null dictionaries;
  - the development study of seed reproducibility (sparsity, dictionary size, training length, data amount, three
    SAE architectures, subspace-level checks);
  - the clean harvest: all four datasets for UMedPT, RAD-DINO, TorchXRayVision, BiomedCLIP and their random-weight
    copies, checked for integrity and reproduced bit for bit on a rerun;
  - the training-only extension (about 260,000 CheXpert and NIH ChestX-ray14 images) for those four encoders;
  - the normalisation of activations, chosen from diagnostics on every encoder.
- **Running:** a comparison of SAE training recipes against the reference implementations.
- **Next:**
  - SAEs on the clean harvest for every encoder and random-weight copy, under the chosen recipe;
  - harvests of MedSigLIP and DINOv2;
  - the text baselines that the NLA work starts from.

## Repository layout

- `src/medinterp/`: library code (data and harvest readers, encoders, dictionaries, evaluation).
- `scripts/`: thin entry points (harvests, SAE sweeps, evaluation, Kaggle run management).
- `configs/`: sweep configurations.
- `tests/`: unit tests (`python -m pytest`).

Compute runs on Kaggle; the laptop only runs the unit tests.

## Licences and data

UMedPT is released by Fraunhofer MEVIS under a non-commercial research licence that does not allow
redistribution. MedSigLIP is provided under the Health AI Developer Foundations terms of use. This repository
contains no weights of either and nothing computed from them (activations, SAEs, codes). Obtain the datasets from their original sources and follow their terms of use.
