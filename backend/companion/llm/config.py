"""Runtime model configuration, independent of benchmark settings."""
from pathlib import Path
import re

import yaml

from .endpoints import ROOT


def load_config(path: Path = ROOT / "config" / "llm.yaml") -> dict:
    try:
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError:
        raise ValueError("llm.yaml: YAMLの形式を確認してください") from None
    if not isinstance(config, dict) or not isinstance(config.get("llm"), dict):
        raise ValueError("llm.yaml: llm が必要です")
    settings = config["llm"]
    candidates = settings.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        raise ValueError("llm.candidates にモデルを指定してください")
    names = set()
    for model in candidates:
        if not isinstance(model, dict):
            raise ValueError("モデルの設定が不正です")
        name = model.get("name")
        if not isinstance(name, str) or not re.fullmatch(r"[\w.-]+", name) or name in names or name == "off":
            raise ValueError("モデル名が不正または重複しています")
        names.add(name)
        if model.get("backend") == "openai":
            if not model.get("model") or "api_key" in model:
                raise ValueError("OpenAIには model を指定し、鍵は環境変数で設定してください")
        elif model.get("backend") == "local":
            if not model.get("model_glob") or not settings.get("server_exe"):
                raise ValueError("local には model_glob と server_exe が必要です")
            for key in ("ngl", "voice_ngl"):
                if key in model and (type(model[key]) is not int or model[key] < 0):
                    raise ValueError(f"{key} は0以上の整数を指定してください")
            for key in ("port", "ctx"):
                if type(settings.get(key)) is not int or settings[key] <= 0:
                    raise ValueError(f"llm.{key} には正の整数を指定してください")
        else:
            raise ValueError("backend は local または openai を指定してください")
        for key in ("params", "sampling"):
            if not isinstance(model.get(key, {}), dict):
                raise ValueError(f"{key} はマッピングで指定してください")
    if not isinstance(config.get("active"), str) or config["active"] not in names:
        raise ValueError("active に登録済みのモデル名を指定してください")
    if type(config.get("max_tokens")) is not int or config["max_tokens"] <= 0:
        raise ValueError("max_tokens には正の整数を指定してください")
    if config.setdefault("back", None) is not None and (
            not isinstance(config["back"], str) or config["back"] not in names):
        raise ValueError("back には登録済みのモデル名または null を指定してください")
    if not isinstance(config.setdefault("share_context_with_api", False), bool):
        raise ValueError("share_context_with_api は true または false を指定してください")
    port = config.setdefault("back_port", 8081)
    if type(port) is not int or not 1 <= port <= 65535 or port == settings.get("port"):
        raise ValueError("back_port にはフロントと異なる有効なポートを指定してください")
    limit = config.setdefault("back_max_tokens", 1536)
    if type(limit) is not int or limit <= 0:
        raise ValueError("back_max_tokens には正の整数を指定してください")
    return config
