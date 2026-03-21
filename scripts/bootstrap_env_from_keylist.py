from __future__ import annotations

import re
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
KEYLIST_PATH = PROJECT_ROOT / "keylist.txt"
ENV_EXAMPLE_PATH = PROJECT_ROOT / ".env.example"
ENV_PATH = PROJECT_ROOT / ".env"


def parse_keylist(raw: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = re.split(r"[：:]\s*", line, maxsplit=1)
        if len(parts) != 2:
            continue
        title, value = parts[0].strip(), parts[1].strip()
        if not value:
            continue
        if "百度" in title and ("AK" in title or "访问应用" in title):
            result["BAIDU_MAP_AK"] = value
        elif "DeepSeek" in title:
            result["LLM_API_KEY"] = value
            result.setdefault("LLM_BASE_URL", "https://api.deepseek.com")
            result.setdefault("LLM_MODEL", "deepseek-chat")
        elif "OpenAI" in title:
            result["OPENAI_API_KEY"] = value
    return result


def parse_env(raw: str) -> dict[str, str]:
    data: dict[str, str] = {}
    for line in raw.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        data[k.strip()] = v.strip()
    return data


def render_env(values: dict[str, str]) -> str:
    ordered_keys = [
        "LLM_API_KEY",
        "LLM_BASE_URL",
        "LLM_MODEL",
        "OPENAI_API_KEY",
        "BAIDU_MAP_AK",
        "RECSYS_DB_HOST",
        "RECSYS_DB_PORT",
        "RECSYS_DB_USER",
        "RECSYS_DB_PASSWORD",
        "RECSYS_DB_NAME",
        "RANDOM_SEED",
    ]
    output = []
    for key in ordered_keys:
        if key in values:
            output.append(f"{key}={values[key]}")
    for key in sorted(values.keys()):
        if key not in ordered_keys:
            output.append(f"{key}={values[key]}")
    return "\n".join(output) + "\n"


def main() -> None:
    if not ENV_EXAMPLE_PATH.exists():
        raise FileNotFoundError(f"Missing template: {ENV_EXAMPLE_PATH}")
    template_values = parse_env(ENV_EXAMPLE_PATH.read_text(encoding="utf-8"))
    current_values = parse_env(ENV_PATH.read_text(encoding="utf-8")) if ENV_PATH.exists() else {}
    merged = {**template_values, **current_values}

    if KEYLIST_PATH.exists():
        key_values = parse_keylist(KEYLIST_PATH.read_text(encoding="utf-8"))
        merged.update(key_values)
    else:
        print("keylist.txt not found, keeping existing .env values.")

    ENV_PATH.write_text(render_env(merged), encoding="utf-8")
    print(f"Generated .env at: {ENV_PATH}")
    print("Loaded keys:", ", ".join(sorted(k for k in merged.keys() if "KEY" in k or "AK" in k)))


if __name__ == "__main__":
    main()
