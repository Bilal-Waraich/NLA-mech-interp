"""The per-dictionary cache of the further measures (scripts/sweep_eval.py)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from sweep_eval import ABLATION_KEY, cached_dictionary, copy_saved_results  # noqa: E402


def test_saved_dictionary_is_reused_after_a_resume_and_recomputed_with_force(tmp_path):
    calls = []

    def compute():
        calls.append(1)
        return {"dictionary": "a", "mean_recovered_share": float(len(calls))}

    saved = tmp_path / "old/further/dictionaries/setting/a.json"
    cached_dictionary(saved, False, compute)
    copy_saved_results([tmp_path / "old"], tmp_path / "new")
    resumed = tmp_path / "new/further/dictionaries/setting/a.json"
    assert cached_dictionary(resumed, False, compute)["mean_recovered_share"] == 1.0 and len(calls) == 1
    assert cached_dictionary(resumed, True, compute)["mean_recovered_share"] == 2.0
    assert not resumed.with_suffix(".tmp").exists()


def test_saved_dictionary_without_the_attribution_ablation_gets_only_that_added(tmp_path):
    path = tmp_path / "d.json"
    cached_dictionary(path, False, lambda: {"dictionary": "a", "mean_recovered_share": 0.9})
    updates = []

    def update():
        updates.append(1)
        return [{"confounder": "sex", "n": 5}]

    never = lambda: (_ for _ in ()).throw(AssertionError("full recompute"))
    result = cached_dictionary(path, False, never, update)
    assert result[ABLATION_KEY][0]["confounder"] == "sex" and result["mean_recovered_share"] == 0.9
    assert cached_dictionary(path, False, never, update)[ABLATION_KEY] and len(updates) == 1

