from loader import load_config


def test_defaults_when_env_empty():
    assert load_config({}) == {"host": "127.0.0.1", "timeout": 30, "debug": False}


def test_env_overrides_parsed_with_types():
    cfg = load_config({"APP_HOST": "0.0.0.0", "APP_TIMEOUT": "15", "APP_DEBUG": "true"})
    assert cfg == {"host": "0.0.0.0", "timeout": 15, "debug": True}


def test_debug_false_strings():
    assert load_config({"APP_DEBUG": "0"})["debug"] is False
    assert load_config({"APP_DEBUG": "false"})["debug"] is False
