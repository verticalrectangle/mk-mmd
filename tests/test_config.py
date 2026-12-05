"""The user configuration's native stamp key: on by default, off by the config file or MK_NATIVE_STAMPS=0."""
from mkmmd import config as CFG


def _stamps(tmp_path, monkeypatch, text=None, env=None):
    path = tmp_path / "config.toml"
    if text is not None:
        path.write_text(text)
    monkeypatch.setenv("MK_CONFIG", str(path))
    if env is None:
        monkeypatch.delenv("MK_NATIVE_STAMPS", raising=False)
    else:
        monkeypatch.setenv("MK_NATIVE_STAMPS", env)
    return CFG.load()["native_stamps"]


def test_native_stamps_are_on_without_a_config(tmp_path, monkeypatch):
    assert _stamps(tmp_path, monkeypatch) is True
    assert _stamps(tmp_path, monkeypatch, text="player = \"\"\n") is True


def test_native_stamps_off_by_the_config_or_the_environment(tmp_path, monkeypatch):
    assert _stamps(tmp_path, monkeypatch, text="native_stamps = false\n") is False
    assert _stamps(tmp_path, monkeypatch, env="0") is False
    assert _stamps(tmp_path, monkeypatch, text="native_stamps = false\n", env="1") is True
    assert _stamps(tmp_path, monkeypatch, text="native_stamps = true\n", env="0") is False
