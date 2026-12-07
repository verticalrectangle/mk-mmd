"""A member whose body is a motion (`[perform] body = false`) may still wear a marionette's threads: a `marionette` of
tails alone (no control, no `from`) ties them to her and keys nothing of her body, so it is taken beside `body = false`;
a marionette with a control (it moves her) is still refused there."""
import json

import pytest

from mkmmd.cli import main as MAIN

HEAD = """[project]
name = "t"
fps = 30
frame0 = 31
duration = 2.0
blend = "build/t.blend"

[[output]]
name = "9x16"
size = [360, 640]

[[prop]]
name = "th"
card = "library:marionette"
slots = { threads = ["head", "back"] }
"""


def cli(argv, capsys):
    with pytest.raises(SystemExit) as e:
        MAIN.main(argv)
    return e.value.code, json.loads(capsys.readouterr().out)


@pytest.fixture(scope="module")
def mannequin(tmp_path_factory):
    d = tmp_path_factory.mktemp("mannequin")
    (d / "m.toml").write_text('[model]\nname = "mq"\nparts = ["mannequin", "mannequin_hair"]\n'
                              f'out = "{d / "out"}"\n[model.needs]\nmannequin = []\n', encoding="utf-8")
    with pytest.raises(SystemExit) as e:
        MAIN.main(["model", "build", str(d / "m.toml"), "--no-cache"])
    assert e.value.code == 0
    return d / "out" / "mq.pmx", d / "out" / "mq.rig.json"


def build(tmp_path, mannequin, capsys, perform):
    text = HEAD + f'\n[[cast]]\nname = "mq"\npmx = "{mannequin[0]}"\nrig = "{mannequin[1]}"\n\n' + perform
    (tmp_path / "mk.toml").write_text(text, encoding="utf-8")
    capsys.readouterr()
    return cli(["build", "--project", str(tmp_path), "--until", "perform"], capsys)


def perform_line(out):
    lines = [ln for ln in out.get("log", []) if "] perform mq " in ln]
    assert lines, out.get("log")
    return json.loads(lines[-1].split("] perform mq ", 1)[1])


def test_tails_alone_beside_body_false_build_and_key_nothing_of_her_body(tmp_path, mannequin, capsys):
    face = '[perform.mq]\nbody = false\nblink = { per_min = 10 }\n'
    code, plain = build(tmp_path, mannequin, capsys, face)
    assert code == 0, plain.get("error")
    code, out = build(tmp_path, mannequin, capsys, face + '\n[perform.mq.marionette]\nprop = "th"\ntails = {}\n')
    assert code == 0, out.get("error")
    # the same face and nothing more: no channel of the body, no marionette plan (no control moves her)
    assert perform_line(out) == perform_line(plain)


def test_a_marionette_with_a_control_is_still_refused_beside_body_false(tmp_path, mannequin, capsys):
    code, out = build(tmp_path, mannequin, capsys,
                      '[perform.mq]\nbody = false\n\n[perform.mq.marionette]\nprop = "th"\nfrom = 0.5\n')
    assert code == 3 and "body = false" in out["error"] and "marionette" in out["error"]
