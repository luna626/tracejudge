from kv_parser import parse_kv


def test_simple_pairs():
    assert parse_kv("host=localhost\nport=8080") == {"host": "localhost", "port": "8080"}


def test_value_containing_equals():
    assert parse_kv("dsn=postgres://u:p@h/db?sslmode=require") == {
        "dsn": "postgres://u:p@h/db?sslmode=require"
    }
