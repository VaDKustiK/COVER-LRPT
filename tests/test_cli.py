import json
from shutil import copyfile

import pytest
import requests
from dotenv import dotenv_values, set_key

from src import cli
from src.demo_refinement import synthetic_seed
from src.project_files import public_file


@pytest.mark.parametrize("command", cli.COMMANDS)
def test_help_routes_to_each_command_without_running_it(command, capsys):
    with pytest.raises(SystemExit) as result:
        cli.main([command, "--help"])
    assert result.value.code == 0
    assert f"usage: cover-lrpt {command}" in capsys.readouterr().out


def test_cli_nested_help_unknown_command_and_return_status(tmp_path, capsys):
    with pytest.raises(SystemExit) as result:
        cli.main(["station", "report", "--help"])
    assert result.value.code == 0
    assert "--norad" in capsys.readouterr().out
    with pytest.raises(SystemExit) as result:
        cli.main(["does-not-exist"])
    assert result.value.code == 2
    manifest = tmp_path / "manifest.json"
    manifest.write_text('{"passes":[]}')
    assert cli.main(["audit", "verify", "--archive", str(tmp_path), "--manifest", str(manifest)]) == 1


def test_fetch_command_saves_only_the_two_meteors(tmp_path, monkeypatch):
    from src import fetch_omms

    response = requests.Response()
    response.status_code = 200
    response._content = b"OBJECT_NAME,NORAD_CAT_ID\nOTHER,123\nMETEOR-M2 3,57166\nMETEOR-M2 4,59051\n"
    monkeypatch.setattr(fetch_omms.requests, "get", lambda url, timeout: response)
    target = tmp_path / "seeds.json"
    cli.main(["fetch-omms", "--output", str(target)])
    assert [row["NORAD_CAT_ID"] for row in json.loads(target.read_bytes())] == ["57166", "59051"]


def test_main_help_explains_automatic_and_manual_commands(capsys):
    with pytest.raises(SystemExit) as result:
        cli.main(["--help"])
    assert result.value.code == 0
    help_text = capsys.readouterr().out
    for name, (_, explanation) in cli.COMMANDS.items():
        assert name in help_text
        assert explanation in " ".join(help_text.split())


@pytest.fixture
def station_env(tmp_path):
    directory = tmp_path / "ground station"
    directory.mkdir()
    (directory / "decoded").mkdir()
    env = directory / ".env"
    copyfile(public_file(".env.example"), env)
    required = {"STATION_ARCHIVE": "decoded", "STATION_LAT": "50", "STATION_LON": "10", "STATION_ALT": "2"}
    assert {key for key, val in dotenv_values(env).items() if not val} == required.keys()
    for key, value in required.items():
        set_key(env, key, value)
    seeds = [synthetic_seed(57166, 320, "METEOR-M2 3"), synthetic_seed(59051, 265, "METEOR-M2 4")]
    return env, seeds


def test_automatic_first_start_and_manual_commands_share_revisions(station_env, monkeypatch, capsys):
    from src import fetch_omms

    env, seeds = station_env
    monkeypatch.chdir(env.parent)
    seed_path = env.parent / "latest_omms.json"
    seed_path.write_text(json.dumps(seeds))
    monkeypatch.setattr(fetch_omms, "download_latest_omms", lambda: pytest.fail("unexpected network use"))
    cli.main(["start", "--once"])
    records = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert {row["norad"] for row in records if row["state"] == "waiting_for_product"} == {57166, 59051}
    assert (env.parent / ".station/station.sqlite3.omms.csv").is_file()
    replacement = seeds[0] | {"MEAN_MOTION": 14.24}
    seed_path.write_text(json.dumps(replacement))
    cli.main(["station", "promote", "--norad", "57166", "--expect-revision", "1", "--omm", str(seed_path)])
    capsys.readouterr()
    cli.main(["start", "--once"])
    capsys.readouterr()
    cli.main(["station", "export"])
    assert json.loads(capsys.readouterr().out) == [replacement, seeds[1]]


def test_seed_errors_are_retryable_and_explicit_paths_are_offline(station_env, tmp_path, monkeypatch, capsys):
    from src import fetch_omms

    env, seeds = station_env
    monkeypatch.chdir(tmp_path)
    calls = []

    def download():
        calls.append(True)
        return seeds[:1] if len(calls) == 1 else seeds

    monkeypatch.setattr(fetch_omms, "download_latest_omms", download)
    args = ["start", "--env-file", str(env), "--once"]
    settings = env.read_text()
    env.write_text(settings + "STATION_SEED_OMM=missing.json\n")
    with pytest.raises(SystemExit) as missing:
        cli.main(args)
    assert missing.value.code == 1
    assert "missing.json" in capsys.readouterr().err
    assert not calls
    env.write_text(settings)
    with pytest.raises(SystemExit):
        cli.main(args)
    assert "expected exactly one OMM" in capsys.readouterr().err
    cli.main(args)
    cli.main(args)
    assert len(calls) == 2
    capsys.readouterr()
    cli.main(["station", "--env-file", str(env), "export"])
    assert json.loads(capsys.readouterr().out) == seeds


def test_incomplete_env_explains_missing_field_before_creating_state(tmp_path, capsys):
    env = tmp_path / ".env"
    env.write_text("STATION_ARCHIVE=decoded\nSTATION_LAT=\n")
    with pytest.raises(SystemExit) as result:
        cli.main(["start", "--env-file", str(env), "--once"])
    assert result.value.code == 1
    assert "set STATION_LAT" in capsys.readouterr().err
    assert not (tmp_path / ".station").exists()
