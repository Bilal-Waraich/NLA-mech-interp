"""Reader of the clean harvest (``medinterp.data.harvest_reader``) on a small synthetic harvest."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from medinterp.data.harvest_reader import HarvestActivations
from medinterp.dictionaries.sae import TopKSAE
from medinterp.eval.image_codes import image_max_codes


def _harvest(tmp_path, sizes=(("a", 30), ("b", 20)), d=8, patches=4, seed=0):
    rng = np.random.default_rng(seed)
    splits = {}
    for i, (name, n) in enumerate(sizes):
        folder = tmp_path / name
        folder.mkdir()
        # Datasets differ in scale and offset, so both normalisations have something to remove.
        tokens = (rng.normal(size=(n, patches, d)) * (i + 1) + 3 * i).astype(np.float16)
        np.save(folder / "tokens.npy", tokens)
        np.save(folder / "rows.npy", np.arange(n))
        train = np.zeros(n, bool)
        train[: int(0.7 * n)] = True
        splits[name] = {"train": train, "val": ~train, "test": np.zeros(n, bool)}
    return splits


def _all(reader, name):
    return torch.cat([x for _, x in reader.iter_token_chunks(name, 7)]).double()


def test_rms_dataset_gives_norm_d_before_centring_and_zero_train_mean(tmp_path):
    splits = _harvest(tmp_path)
    reader = HarvestActivations(tmp_path, splits, "rms_dataset")
    assert reader.n_patches == 4 and reader.d_model == 8 and reader.blocks["b"].n_images == 20
    for name in ("a", "b"):
        x = _all(reader, name)
        uncentred = x + torch.from_numpy(reader.stats["means"][name]).double()
        assert torch.allclose(uncentred.norm(dim=1), torch.full((x.shape[0],), 8.0, dtype=torch.float64), atol=1e-3)
        train_tokens = x.view(-1, 4, 8)[torch.from_numpy(splits[name]["train"])].reshape(-1, 8)
        assert train_tokens.mean(0).abs().max() < 1e-3
        # Val images were not used: their mean is not forced to zero.
        assert x.view(-1, 4, 8)[torch.from_numpy(splits[name]["val"])].mean((0, 1)).abs().max() > 1e-3


def test_scale_global_sets_mean_train_norm_to_sqrt_d_and_centres_over_all_train_tokens(tmp_path):
    splits = _harvest(tmp_path)
    reader = HarvestActivations(tmp_path, splits, "scale_global")
    train = torch.cat([_all(reader, n).view(-1, 4, 8)[torch.from_numpy(splits[n]["train"])].reshape(-1, 8)
                       for n in ("a", "b")])
    assert train.mean(0).abs().max() < 1e-3
    uncentred = train + torch.from_numpy(reader.stats["mean"]).double()
    assert uncentred.norm(dim=1).mean().item() == pytest.approx(np.sqrt(8), rel=1e-3)
    # One mean for all datasets: each dataset keeps its own offset.
    assert _all(reader, "b").mean(0).mean() - _all(reader, "a").mean(0).mean() > 1.0


def test_raw_reads_the_stored_values_and_tokens_matches_chunks(tmp_path):
    _harvest(tmp_path)
    reader = HarvestActivations(tmp_path, None, "raw")
    stored = np.load(tmp_path / "a/tokens.npy").astype(np.float32).reshape(-1, 8)
    assert np.array_equal(_all(reader, "a").float().numpy(), stored)
    assert torch.equal(reader.tokens("a", [2, 3]), torch.from_numpy(stored[8:16]))


def test_reader_refuses_incomplete_harvests_and_wrong_masks(tmp_path):
    splits = _harvest(tmp_path)
    with pytest.raises(ValueError, match="needs the split"):
        HarvestActivations(tmp_path, None, "rms_dataset")
    bad = {**splits, "a": {k: v[:-1] for k, v in splits["a"].items()}}
    with pytest.raises(ValueError, match="in the split"):
        HarvestActivations(tmp_path, bad, "rms_dataset")
    np.save(tmp_path / "b/rows.npy", np.arange(1, 21))
    with pytest.raises(ValueError, match="every row"):
        HarvestActivations(tmp_path, splits, "rms_dataset")


def test_reader_works_with_the_image_code_pipeline(tmp_path):
    splits = _harvest(tmp_path)
    reader = HarvestActivations(tmp_path, splits, "rms_dataset")
    g = torch.Generator().manual_seed(0)
    W_dec = torch.nn.functional.normalize(torch.randn(16, 8, generator=g), dim=1)
    sae = TopKSAE(W_dec.T.clone(), torch.zeros(16), W_dec, torch.zeros(8), 3)
    codes = image_max_codes(reader, sae, images_per_chunk=5)
    assert codes["a"].shape == (30, 16) and codes["b"].shape == (20, 16)


def test_rms_dataset_reproduces_the_archived_centring_when_every_image_counts_as_train(tmp_path):
    from medinterp.data.archive import DEFAULT_RUN_DIR, ArchivedActivations
    if not (DEFAULT_RUN_DIR / "activations.safetensors").exists():
        pytest.skip("needs the archived thesis harvest")
    archive = ArchivedActivations(centred=False)
    centred = ArchivedActivations(centred=True)
    (tmp_path / "tb").mkdir()
    raw = torch.cat([x for _, x in archive.iter_token_chunks("tb", 256)])
    n = archive.blocks["tb"].n_images
    np.save(tmp_path / "tb/tokens.npy", raw.view(n, 49, -1).numpy().astype(np.float16))
    np.save(tmp_path / "tb/rows.npy", np.arange(n))
    every = {"tb": {"train": np.ones(n, bool), "val": np.zeros(n, bool), "test": np.zeros(n, bool)}}
    mine = torch.cat([x for _, x in HarvestActivations(tmp_path, every, "rms_dataset").iter_token_chunks("tb", 256)])
    theirs = torch.cat([x for _, x in centred.iter_token_chunks("tb", 256)])
    cos = torch.nn.functional.cosine_similarity(mine, theirs, dim=1)
    assert cos.min() > 0.999 and (mine - theirs).norm(dim=1).max() / 1024 < 0.01


def _train_tokens(reader, splits, names=("a", "b")):
    return torch.cat([_all(reader, n).view(-1, 4, 8)[torch.from_numpy(splits[n]["train"])].reshape(-1, 8)
                      for n in names])


def test_balanced_global_centres_at_the_mean_of_dataset_means_and_scales_to_sqrt_d(tmp_path):
    splits = _harvest(tmp_path, sizes=(("a", 40), ("b", 10)))
    reader = HarvestActivations(tmp_path, splits)
    assert reader.normalisation == "balanced_global"
    stats = reader.stats
    # Balanced: the centre is halfway between the dataset means, not pulled towards the larger dataset.
    halfway = (stats["dataset_means"]["a"].astype(np.float64) + stats["dataset_means"]["b"]) / 2
    assert np.allclose(stats["centre"], halfway, atol=1e-5)
    train = _train_tokens(reader, splits)
    assert train.norm(dim=1).mean().item() == pytest.approx(np.sqrt(8), rel=1e-3)
    # The pooled train mean is not zero: dataset a has 4x the train images of b.
    assert train.mean(0).abs().max() > 1e-2
    raw = np.load(tmp_path / "a" / "tokens.npy").astype(np.float64).reshape(-1, 8)
    manual = (raw - stats["centre"].astype(np.float64)) * stats["scale"]
    assert np.allclose(_all(reader, "a").numpy(), manual, atol=1e-3)


def test_balanced_global_takes_a_given_centre(tmp_path):
    splits = _harvest(tmp_path)
    centre = np.full(8, 0.5)
    reader = HarvestActivations(tmp_path, splits, centre=centre)
    assert np.allclose(reader.stats["centre"], centre) and reader.stats["centre_given"]
    with pytest.raises(ValueError):
        HarvestActivations(tmp_path, splits, "rms_dataset", centre=centre)


def test_whitened_gives_identity_covariance_on_train_tokens(tmp_path):
    splits = _harvest(tmp_path, sizes=(("a", 300), ("b", 200)))
    reader = HarvestActivations(tmp_path, splits, "whitened")
    train = _train_tokens(reader, splits)
    # Whitening uses the second moment about the balanced centre, so that moment is the identity.
    second = train.T @ train / train.shape[0]
    assert torch.allclose(second, torch.eye(8, dtype=torch.float64), atol=1e-3)


def test_dataset_roots_written_by_separate_runs_read_as_one_harvest(tmp_path):
    from medinterp.data.harvest_reader import merged_dataset_roots
    (tmp_path / "full").mkdir()
    splits = _harvest(tmp_path / "full")
    for name, run in (("a", "run1"), ("b", "run2")):
        (tmp_path / run).mkdir()
        (tmp_path / run / name).symlink_to(tmp_path / "full" / name, target_is_directory=True)
    root = merged_dataset_roots("enc", [tmp_path / "run1", tmp_path / "run2"], ["a", "b"], tmp_path / "merge")
    merged = HarvestActivations(root, splits, "balanced_global", datasets=["a", "b"])
    direct = HarvestActivations(tmp_path / "full", splits, "balanced_global", datasets=["a", "b"])
    for name in ("a", "b"):
        assert torch.equal(_all(merged, name), _all(direct, name))
    with pytest.raises(FileNotFoundError, match="enc2/b"):
        merged_dataset_roots("enc2", [tmp_path / "run1"], ["a", "b"], tmp_path / "merge")
