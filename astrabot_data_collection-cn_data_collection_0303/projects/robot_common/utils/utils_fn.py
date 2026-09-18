import logging
import os
import os.path as osp
import platform
from copy import copy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, List, Optional, Dict
import torch


def none_or_int(value):
    if value == "None":
        return None
    return int(value)


def inside_slurm():
    """Check whether the python process was launched through slurm"""
    # TODO(rcadene): return False for interactive mode `--pty bash`
    return "SLURM_JOB_ID" in os.environ


def auto_select_torch_device() -> torch.device:
    """Tries to select automatically a torch device."""
    if torch.cuda.is_available():
        logging.info("Cuda backend detected, using cuda.")
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        logging.info("Metal backend detected, using cuda.")
        return torch.device("mps")
    else:
        logging.warning(
            "No accelerated backend detected. Using default cpu, this will be slow."
        )
        return torch.device("cpu")


def get_safe_torch_device(try_device: str, log: bool = False) -> torch.device:
    """Given a string, return a torch.device with checks on whether the device is available."""
    match try_device:
        case "cuda":
            assert torch.cuda.is_available()
            device = torch.device("cuda")
        case "mps":
            assert torch.backends.mps.is_available()
            device = torch.device("mps")
        case "cpu":
            device = torch.device("cpu")
            if log:
                logging.warning("Using CPU, this will be slow.")
        case _:
            device = torch.device(try_device)
            if log:
                logging.warning(f"Using custom {try_device} device.")

    return device


def get_safe_dtype(dtype: torch.dtype, device: str | torch.device):
    """
    mps is currently not compatible with float64
    """
    if isinstance(device, torch.device):
        device = device.type
    if device == "mps" and dtype == torch.float64:
        return torch.float32
    else:
        return dtype


def is_torch_device_available(try_device: str) -> bool:
    if try_device == "cuda":
        return torch.cuda.is_available()
    elif try_device == "mps":
        return torch.backends.mps.is_available()
    elif try_device == "cpu":
        return True
    else:
        raise ValueError(f"Unknown device '{try_device}.")


def is_amp_available(device: str):
    if device in ["cuda", "cpu"]:
        return True
    elif device == "mps":
        return False
    else:
        raise ValueError(f"Unknown device '{device}.")


def init_logging(level: int = logging.INFO):
    def custom_format(record):
        fnameline = f"{record.pathname.split('.')[0]}:{record.lineno}"
        message = f"{record.levelname} {fnameline[-25:]:>25} {record.msg}"
        return message
        # dt = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        # fnameline = f"{record.pathname}:{record.lineno}"
        # message = f"{record.levelname} {dt} {fnameline[-15:]:>15} {record.msg}"
        # return message

    logging.basicConfig(level=level)

    for handler in logging.root.handlers[:]:
        logging.root.removeHandler(handler)

    formatter = logging.Formatter()
    formatter.format = custom_format
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logging.getLogger().addHandler(console_handler)


def format_big_number(num, precision=0):
    suffixes = ["", "K", "M", "B", "T", "Q"]
    divisor = 1000.0

    for suffix in suffixes:
        if abs(num) < divisor:
            return f"{num:.{precision}f}{suffix}"
        num /= divisor

    return num


def _relative_path_between(path1: Path, path2: Path) -> Path:
    """Returns path1 relative to path2."""
    path1 = path1.absolute()
    path2 = path2.absolute()
    try:
        return path1.relative_to(path2)
    except ValueError:  # most likely because path1 is not a subpath of path2
        common_parts = Path(osp.commonpath([path1, path2])).parts
        return Path(
            "/".join(
                [".."] * (len(path2.parts) - len(common_parts))
                + list(path1.parts[len(common_parts) :])
            )
        )


def print_cuda_memory_usage():
    """Use this function to locate and debug memory leak."""
    import gc

    gc.collect()
    # Also clear the cache if you want to fully release the memory
    torch.cuda.empty_cache()
    print(
        "Current GPU Memory Allocated: {:.2f} MB".format(
            torch.cuda.memory_allocated(0) / 1024**2
        )
    )
    print(
        "Maximum GPU Memory Allocated: {:.2f} MB".format(
            torch.cuda.max_memory_allocated(0) / 1024**2
        )
    )
    print(
        "Current GPU Memory Reserved: {:.2f} MB".format(
            torch.cuda.memory_reserved(0) / 1024**2
        )
    )
    print(
        "Maximum GPU Memory Reserved: {:.2f} MB".format(
            torch.cuda.max_memory_reserved(0) / 1024**2
        )
    )


def capture_timestamp_utc():
    return datetime.now(timezone.utc)


def say(text, blocking=False):
    # Check if mac, linux, or windows.
    if platform.system() == "Darwin":
        cmd = f'say "{text}"'
        if not blocking:
            cmd += " &"
    elif platform.system() == "Linux":
        cmd = f'spd-say "{text}"'
        if blocking:
            cmd += "  --wait"
    elif platform.system() == "Windows":
        # TODO(rcadene): Make blocking option work for Windows
        cmd = (
            'PowerShell -Command "Add-Type -AssemblyName System.Speech; '
            f"(New-Object System.Speech.Synthesis.SpeechSynthesizer).Speak('{text}')\""
        )

    os.system(cmd)


def log_say(text, play_sounds, blocking=False):
    logging.info(text)

    if play_sounds:
        say(text, blocking)


def get_channel_first_image_shape(image_shape: tuple) -> tuple:
    shape = copy(image_shape)
    if shape[2] < shape[0] and shape[2] < shape[1]:  # (h, w, c) -> (c, h, w)
        shape = (shape[2], shape[0], shape[1])
    elif not (shape[0] < shape[1] and shape[0] < shape[2]):
        raise ValueError(image_shape)

    return shape


def has_method(cls: object, method_name: str):
    return hasattr(cls, method_name) and callable(getattr(cls, method_name))


def force_getenv(key: str) -> str:
    """getenv which raises an error if the key is not found"""
    if (value := os.getenv(key)) is None:
        raise ValueError(f"Environment variable {key} not found.")
    else:
        return value


def get_package_root() -> Path:
    """Get the root path of the package

    Returns:
        Path: the root path of the package
    """
    return Path(__file__).parent.parent


def class_name_to_snake_case(name: str) -> str:
    """Convert CamelCase to snake_case."""
    import re

    s1 = re.sub("(.)([A-Z][a-z]+)", r"\1_\2", name)
    return re.sub("([a-z0-9])([A-Z])", r"\1_\2", s1).lower()


def parse_cli_overrides(namespaces: List[str], unknown: Optional[List[str]] = None) -> Dict[str, Dict[str, Any]]:
    """
    Parse CLI overrides for the provided first-level namespaces in the form of:
      --<ns>.xxx value, --<ns>.xxx=value

    Returns a dict mapping each namespace to a dict of keys/values.
    - Supports nested keys: --<ns>.optim.lr 1e-4 -> {"optim": {"lr": 1e-4}}
    - Type conversion: true/false -> bool, none -> None, ints/floats -> numbers
    - Flags without value (next token starts with -- or missing) -> True
    """

    def convert_value(raw: str) -> Any:
        lower = raw.lower()
        if lower == "true":
            return True
        if lower == "false":
            return False
        if lower == "none":
            return None
        # numeric
        try:
            if raw.isdigit() or (raw.startswith("-") and raw[1:].isdigit()):
                return int(raw)
            return float(raw)
        except ValueError:
            # list by comma
            if "," in raw:
                return [convert_value(part) for part in raw.split(",")]
            return raw

    def set_nested(d: Dict[str, Any], dotted_key: str, value: Any) -> None:
        parts = dotted_key.split(".") if dotted_key else []
        current = d
        for p in parts[:-1]:
            if p not in current or not isinstance(current[p], dict):
                current[p] = {}
            current = current[p]
        if parts:
            current[parts[-1]] = value

    if unknown is None:
        # Fallback to sys.argv scan if unknown not provided
        import sys
        unknown = sys.argv[1:]

    result: Dict[str, Dict[str, Any]] = {ns: {} for ns in namespaces}
    i = 0
    while i < len(unknown):
        token = unknown[i]
        matched_ns = None
        key_part = None
        for ns in namespaces:
            prefix = f"--{ns}."
            if isinstance(token, str) and token.startswith(prefix):
                matched_ns = ns
                key_part = token[len(prefix):]
                break
        if matched_ns is None:
            i += 1
            continue

        value: Any
        # Support --ns.key=value style
        if "=" in key_part:
            key, raw_value = key_part.split("=", 1)
            value = convert_value(raw_value)
            set_nested(result[matched_ns], key, value)
            i += 1
            continue

        # Otherwise expect a following token as value, unless next is another --flag
        next_token = unknown[i + 1] if (i + 1) < len(unknown) else None
        if next_token is None or (isinstance(next_token, str) and next_token.startswith("--")):
            # flag without explicit value => True
            set_nested(result[matched_ns], key_part, True)
            i += 1
            continue

        # Use the next token as value
        value = convert_value(next_token)
        set_nested(result[matched_ns], key_part, value)
        i += 2
    return result