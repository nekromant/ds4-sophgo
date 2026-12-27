from __future__ import annotations

import hashlib
import os
from pathlib import Path

import pytest

from bmodel_tools import source
from bmodel_tools.errors import SourceResolutionError

SHA = "a" * 40


class FakeSnapshot:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.calls: list[dict[str, object]] = []

    def __call__(self, **kwargs: object) -> str:
        self.calls.append(kwargs)
        return str(self.path)


def _snapshot(tmp_path: Path, *, config: bool = True) -> tuple[Path, FakeSnapshot]:
    path = tmp_path / "models--org--model" / "snapshots" / SHA
    path.mkdir(parents=True)
    if config:
        (path / "config.json").write_text('{"model_type": "qwen2"}', encoding="utf-8")
    (path / "tokenizer.json").write_text('{"version": "1.0"}', encoding="utf-8")
    (path / "tokenizer_config.json").write_text('{"model_max_length": 32768}', encoding="utf-8")
    return path, FakeSnapshot(path)


def _digest(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def test_hf_info_patterns_revision_and_hashes(tmp_path: Path) -> None:
    path, fake = _snapshot(tmp_path)
    resolved = source.resolve_source(
        "Qwen/Qwen2.5-1.5B-Instruct",
        mode="info",
        revision="main",
        snapshot_download=fake,
    )

    assert len(fake.calls) == 1
    call = fake.calls[0]
    assert call["repo_id"] == "Qwen/Qwen2.5-1.5B-Instruct"
    assert call["revision"] == "main"
    patterns = call["allow_patterns"]
    assert "config.json" in patterns
    assert "tokenizer*" in patterns
    assert "*.safetensors" not in patterns
    assert "model.safetensors.index.json" not in patterns
    assert "cache_dir" not in call

    assert resolved.kind == "hf_repo"
    assert resolved.config_path == path / "config.json"
    assert resolved.resolved_revision == SHA
    assert resolved.files["config.json"].startswith("sha256:")
    assert resolved.files["tokenizer.json"] == _digest(b'{"version": "1.0"}')
    assert resolved.gguf_sha256 is None


def test_ensure_conversion_files_fetches_weight_patterns(tmp_path: Path) -> None:
    path, fake = _snapshot(tmp_path)
    resolved = source.resolve_source(
        "org/model",
        mode="convert",
        snapshot_download=fake,
        compute_hashes=False,
    )
    assert list(fake.calls[0]["allow_patterns"]) == list(source.INFO_ALLOW_PATTERNS)

    full = source.ensure_conversion_files(resolved, snapshot_download=fake)
    assert list(fake.calls[-1]["allow_patterns"]) == list(source.CONVERSION_ALLOW_PATTERNS)
    assert full.root == path
    assert full.config_path == path / "config.json"


def test_ensure_conversion_files_is_a_noop_for_local_sources(
    tmp_path: Path,
    hf_dir: Path,
) -> None:
    resolved = source.resolve_source(str(hf_dir), mode="convert", compute_hashes=False)
    calls = []

    def downloader(**kwargs):
        calls.append(kwargs)
        return str(hf_dir)

    full = source.ensure_conversion_files(resolved, snapshot_download=downloader)
    assert calls == []
    assert full is resolved


def test_download_uses_conversion_patterns(tmp_path: Path) -> None:
    _, fake = _snapshot(tmp_path)
    source.resolve_source(
        "org/model",
        mode="download",
        revision="v1",
        snapshot_download=fake,
    )
    patterns = fake.calls[0]["allow_patterns"]
    assert "*.safetensors" in patterns
    assert "*.safetensors.index.json" in patterns
    assert "model.safetensors.index.json" in patterns
    assert "config.json" in patterns
    assert fake.calls[0]["revision"] == "v1"


def test_hf_home_is_honored_without_invented_cache_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hf_home = tmp_path / "hf-home"
    monkeypatch.setenv("HF_HOME", str(hf_home))
    _, fake = _snapshot(tmp_path)

    seen: dict[str, str | None] = {}

    def checking_download(**kwargs: object) -> str:
        seen["HF_HOME"] = os.environ.get("HF_HOME")
        return fake(**kwargs)

    source.resolve_source("org/model", mode="info", snapshot_download=checking_download)
    assert seen["HF_HOME"] == str(hf_home)
    assert "cache_dir" not in fake.calls[0]


def test_gguf_file_in_repo_is_explicit(tmp_path: Path) -> None:
    path, fake = _snapshot(tmp_path)
    gguf = path / "model-Q4_K_M.gguf"
    gguf.write_bytes(b"GGUF synthetic")

    resolved = source.resolve_source(
        "org/model-GGUF",
        mode="info",
        file="model-Q4_K_M.gguf",
        revision="dev",
        snapshot_download=fake,
    )
    patterns = fake.calls[0]["allow_patterns"]
    assert "model-Q4_K_M.gguf" in patterns
    assert "config.json" in patterns
    assert resolved.kind == "hf_repo"
    assert resolved.gguf_path == gguf
    assert resolved.gguf_sha256 == _digest(b"GGUF synthetic")
    assert resolved.files["model-Q4_K_M.gguf"] == _digest(b"GGUF synthetic")


def test_missing_gguf_file_is_rejected(tmp_path: Path) -> None:
    _, fake = _snapshot(tmp_path)
    with pytest.raises(SourceResolutionError, match="does not exist"):
        source.resolve_source(
            "org/model",
            mode="info",
            file="missing.gguf",
            snapshot_download=fake,
        )


def test_multiple_gguf_files_without_file_are_rejected(tmp_path: Path) -> None:
    path, fake = _snapshot(tmp_path, config=False)
    (path / "a.gguf").write_bytes(b"a")
    (path / "b.gguf").write_bytes(b"b")
    with pytest.raises(SourceResolutionError, match="multiple GGUF files"):
        source.resolve_source("org/model", mode="info", snapshot_download=fake)


def test_local_hf_directory_is_read_in_place_without_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = tmp_path / "local-hf"
    directory.mkdir()
    (directory / "config.json").write_text('{"model_type": "qwen2"}', encoding="utf-8")
    (directory / "tokenizer.json").write_text('{"tokens": []}', encoding="utf-8")
    (directory / "model.safetensors.index.json").write_text("{}", encoding="utf-8")

    def fail_download(**kwargs: object) -> str:
        raise AssertionError("network access is forbidden for local sources")

    resolved = source.resolve_source(
        str(directory),
        mode="info",
        snapshot_download=fail_download,
    )
    assert resolved.kind == "local_hf"
    assert resolved.config_path == directory / "config.json"
    assert resolved.resolved_revision == "local"
    assert resolved.files["config.json"] == _digest(b'{"model_type": "qwen2"}')
    assert resolved.files["tokenizer.json"] == _digest(b'{"tokens": []}')
    assert resolved.files["model.safetensors.index.json"] == _digest(b"{}")


def test_local_gguf_is_read_in_place_without_network(
    tmp_path: Path,
) -> None:
    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(b"GGUF local")

    def fail_download(**kwargs: object) -> str:
        raise AssertionError("network access is forbidden for local sources")

    resolved = source.resolve_source(str(gguf), mode="convert", snapshot_download=fail_download)
    assert resolved.kind == "local_gguf"
    assert resolved.gguf_path == gguf
    assert resolved.gguf_sha256 == _digest(b"GGUF local")
    assert resolved.files["model.gguf"] == _digest(b"GGUF local")


def test_info_resolution_can_skip_gguf_payload_hashing(tmp_path: Path) -> None:
    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(b"GGUF local")
    resolved = source.resolve_source(str(gguf), mode="info", compute_hashes=False)
    assert resolved.kind == "local_gguf"
    assert resolved.gguf_path == gguf
    assert resolved.files == {}
    assert resolved.gguf_sha256 is None


def test_local_directory_gguf_selection(tmp_path: Path) -> None:
    directory = tmp_path / "gguf-dir"
    directory.mkdir()
    (directory / "one.gguf").write_bytes(b"one")
    resolved = source.resolve_source(str(directory), mode="info")
    assert resolved.kind == "local_gguf"
    assert resolved.gguf_path == directory / "one.gguf"


def test_local_gguf_selection_with_file(tmp_path: Path) -> None:
    directory = tmp_path / "gguf-dir"
    directory.mkdir()
    (directory / "one.gguf").write_bytes(b"one")
    (directory / "two.gguf").write_bytes(b"two")
    resolved = source.resolve_source(str(directory), mode="info", file="two.gguf")
    assert resolved.gguf_path == directory / "two.gguf"


def test_directory_without_config_or_gguf_is_rejected(tmp_path: Path) -> None:
    directory = tmp_path / "empty"
    directory.mkdir()
    with pytest.raises(SourceResolutionError, match="no config.json and no GGUF"):
        source.resolve_source(str(directory), mode="info")


def test_missing_path_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(SourceResolutionError, match="does not exist"):
        source.resolve_source(str(tmp_path / "missing.gguf"), mode="info")
