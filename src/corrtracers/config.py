from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

from corrtracers.utils import get_key_recursive


def get_parser(**kwargs) -> argparse.ArgumentParser:
    defaults = {
        "formatter_class": argparse.RawDescriptionHelpFormatter,
    }
    kwargs = {**defaults, **kwargs}
    parser = argparse.ArgumentParser(**kwargs)  # type: ignore[arg-type]
    parser.add_argument("config_file", type=str, help="Path to .toml config file")
    return parser


def read_config_from_file(config_file: str | Path) -> dict[str, Any]:
    import tomli

    with open(config_file, mode="rb") as file:
        return tomli.load(file)


def read_config_from_cli(args: Sequence[str] | None = None, **kwargs) -> dict[str, Any]:
    parser = get_parser(**kwargs)
    parsed_args = parser.parse_args(args=args)
    return read_config_from_file(parsed_args.config_file)


class ConfigException(Exception):
    pass


class Config:
    def __init__(
        self,
        config: dict[str, Any],
        sep: str = ".",
        config_file: str | Path | None = None,
    ):
        self._config = config
        self.sep = sep
        self.config_file = config_file

    @classmethod
    def from_file(cls, filename: str | Path, sep: str = ".") -> "Config":
        config = read_config_from_file(filename)
        return cls(config, sep=sep, config_file=filename)

    @classmethod
    def from_cli(cls, sep: str = ".", **kwargs):
        parser = get_parser(**kwargs)
        parsed_args = parser.parse_args()
        config = read_config_from_file(parsed_args.config_file)
        return cls(config, sep=sep, config_file=parsed_args.config_file)

    @classmethod
    def from_json(cls, json_str: str, sep: str = "."):
        config = json.loads(json_str)
        return cls(config, sep=sep)

    def to_dict(self) -> dict[str, Any]:
        return self._config

    def to_json(self, **kwargs) -> str:
        return json.dumps(self._config, **kwargs)

    def __getitem__(self, item: str):
        try:
            return get_key_recursive(self._config, item, sep=self.sep, silent=False)
        except Exception:
            raise ConfigException(f"Could not get key {item} from configuration file")

    def get(self, item: str, default: Any):
        return get_key_recursive(
            self._config, item, sep=self.sep, silent=True, fallback=default
        )
