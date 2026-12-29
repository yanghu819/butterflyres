"""Exercise real distributed checkpoint files on CPU with a tiny model."""

import copy
import json

import pytest
import torch

from experiments import checkpoints


def tiny_model():
    model = torch.nn.Linear(3, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.02)
    model(torch.ones(2, 3)).sum().backward()
    optimizer.step()
    return model, optimizer


def test_save_and_restore_training_and_evaluation(tmp_path):
    model, opt = tiny_model()
    assert checkpoints.load_ckpt(tmp_path, model, opt) == 0
    initial = copy.deepcopy(model.state_dict())
    initial_opt = copy.deepcopy(opt.state_dict())
    checkpoints.save_ckpt(tmp_path, 7, model, opt, 0)
    step, path = checkpoints.checkpoint_info(tmp_path)
    assert step == 7 and path == tmp_path / "ckpt_step_000007"
    assert not (tmp_path / ".latest.json.tmp").exists()

    # A stop request immediately after the periodic save must preserve it.
    opt.step()
    checkpoints.save_ckpt(tmp_path, 7, model, opt, 0)
    assert checkpoints.load_ckpt(tmp_path, model, opt) == 7
    torch.testing.assert_close(model.state_dict(), initial, atol=0, rtol=0)
    torch.testing.assert_close(opt.state_dict(), initial_opt, atol=0, rtol=0)
    restored = torch.nn.Linear(3, 2)
    assert checkpoints.load_eval_checkpoint(restored, (step, path)) == 7
    torch.testing.assert_close(restored.state_dict(), initial, atol=0, rtol=0)

    checkpoints.save_ckpt(tmp_path, 9, model, opt, 0)
    with pytest.raises(FileExistsError):
        checkpoints.save_ckpt(tmp_path, 7, model, opt, 0)
    assert checkpoints.checkpoint_info(tmp_path)[0] == 9
    assert (path / ".metadata").exists()


def test_missing_and_stale_checkpoint_pointers(tmp_path):
    with pytest.raises(FileNotFoundError, match="latest.json"):
        checkpoints.checkpoint_info(tmp_path)
    missing = tmp_path / "ckpt_step_000009"
    missing.mkdir()
    with pytest.raises(FileNotFoundError, match="latest.json"):
        checkpoints.load_ckpt(tmp_path, None, None)
    (tmp_path / "latest.json").write_text(json.dumps({"step": 9, "path": str(missing)}))
    with pytest.raises(FileNotFoundError, match="metadata"):
        checkpoints.load_ckpt(tmp_path, None, None)


def test_inconsistent_step_rejected(tmp_path):
    model, opt = tiny_model()
    checkpoints.save_ckpt(tmp_path, 7, model, opt, 0)
    marker = tmp_path / "latest.json"
    info = json.loads(marker.read_text())
    marker.write_text(json.dumps({**info, "step": 17}))
    with pytest.raises(ValueError, match="differs"):
        checkpoints.load_ckpt(tmp_path, model, opt)
    with pytest.raises(ValueError, match="differs"):
        checkpoints.load_eval_checkpoint(model, checkpoints.checkpoint_info(tmp_path))


def test_interrupted_save_preserves_previous_checkpoint(tmp_path, monkeypatch):
    model, opt = tiny_model()
    checkpoints.save_ckpt(tmp_path, 7, model, opt, 0)

    def interrupted(*args, **kwargs):
        raise OSError("write failed")

    monkeypatch.setattr(checkpoints.dcp, "save", interrupted)
    with pytest.raises(OSError, match="write failed"):
        checkpoints.save_ckpt(tmp_path, 8, model, opt, 0)
    assert checkpoints.load_ckpt(tmp_path, model, opt) == 7


def test_process_group_barrier(monkeypatch):
    called = []
    monkeypatch.setattr(checkpoints.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(checkpoints.dist, "barrier", lambda: called.append(True))
    checkpoints._barrier()
    assert called == [True]
