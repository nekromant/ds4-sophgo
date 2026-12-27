from __future__ import annotations

from pathlib import Path

from bmodel_tools.compiler.state import (
    empty_state,
    file_sha256,
    is_net_complete,
    load_state,
    record_failure,
    record_success,
    save_state,
)


def _artifacts(tmp_path: Path) -> tuple[Path, Path]:
    mlir = tmp_path / "net.mlir"
    bmodel = tmp_path / "net.bmodel"
    mlir.write_text("mlir", encoding="utf-8")
    bmodel.write_bytes(b"bmodel")
    return mlir, bmodel


def test_record_and_resume_completion(tmp_path: Path) -> None:
    recipe_hash = "sha256:" + "a" * 64
    mlir, bmodel = _artifacts(tmp_path)
    state = empty_state(recipe_hash)
    record_success(
        state,
        net="embedding",
        mlir_path=mlir,
        bmodel_path=bmodel,
        argv=["model_deploy.py"],
        recipe_hash=recipe_hash,
    )
    state_path = tmp_path / "state.json"
    save_state(state_path, state)

    loaded = load_state(state_path, recipe_hash=recipe_hash)
    assert loaded["nets"]["embedding"]["status"] == "complete"
    assert loaded["nets"]["embedding"]["size"] == 6
    assert is_net_complete(loaded, "embedding", bmodel, recipe_hash=recipe_hash)


def test_changed_recipe_or_bmodel_invalidates_resume(tmp_path: Path) -> None:
    recipe_hash = "sha256:" + "a" * 64
    mlir, bmodel = _artifacts(tmp_path)
    state = empty_state(recipe_hash)
    record_success(
        state,
        net="embedding",
        mlir_path=mlir,
        bmodel_path=bmodel,
        argv=[],
        recipe_hash=recipe_hash,
    )
    assert not is_net_complete(
        state, "embedding", bmodel, recipe_hash="sha256:" + "b" * 64
    )
    bmodel.write_bytes(b"changed")
    assert not is_net_complete(state, "embedding", bmodel, recipe_hash=recipe_hash)


def test_corrupt_or_foreign_state_is_ignored(tmp_path: Path) -> None:
    path = tmp_path / "state.json"
    path.write_text("not json", encoding="utf-8")
    assert load_state(path, recipe_hash="sha256:" + "a" * 64)["nets"] == {}

    path.write_text('{"version": 99, "nets": {}}', encoding="utf-8")
    assert load_state(path, recipe_hash="sha256:" + "a" * 64)["nets"] == {}

    path.write_text(
        '{"version": 1, "recipe_hash": "x", "nets": {"embedding": {}}}',
        encoding="utf-8",
    )
    assert load_state(path, recipe_hash="sha256:" + "a" * 64)["nets"] == {}


def test_failed_net_keeps_previous_entry_status(tmp_path: Path) -> None:
    state = empty_state("sha256:" + "a" * 64)
    state["nets"]["block_0"] = {"status": "complete", "bmodel_sha256": "x"}
    record_failure(state, net="block_0", reason="boom")
    assert state["nets"]["block_0"]["status"] == "failed"
    assert state["nets"]["block_0"]["bmodel_sha256"] == "x"
    assert state["nets"]["block_0"]["reason"] == "boom"


def test_file_hash_is_stable(tmp_path: Path) -> None:
    path = tmp_path / "file"
    path.write_bytes(b"abc")
    assert file_sha256(path) == file_sha256(path)
    assert file_sha256(path).startswith("sha256:")
