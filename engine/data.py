import os
import tempfile
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

import torch

URL = (
    "https://raw.githubusercontent.com/GITenberg/The-Complete-Works-of-William-Shakespeare_100/"
    "c6728ea4a6edd5f1bfabd31324dbd509b2c6f29a/100-0.txt"
)
SHA = "17d47ae375676f7576feb3d931784223865403a18537707f9a567247015d6781"
PATH = Path(__file__).resolve().parents[1] / "data/100-0.txt"


def corpus():
    if not PATH.is_file():
        with urlopen(URL, timeout=60) as response:
            raw = response.read()
        if sha256(raw).hexdigest() != SHA:
            raise ValueError("Downloaded Shakespeare checksum mismatch")
        PATH.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=PATH.parent, delete=False) as tmp:
            tmp.write(raw)
        os.replace(tmp.name, PATH)
    raw = PATH.read_bytes()
    if sha256(raw).hexdigest() != SHA:
        raise ValueError("Cached Shakespeare checksum mismatch")
    start = raw.index(b"\n", raw.index(b"*** START OF THIS PROJECT GUTENBERG"))
    end = raw.index(b"*** END OF THIS PROJECT GUTENBERG", start)
    body = raw[start + 1 : end].replace(b"\r\n", b"\n")
    tokens = torch.frombuffer(bytearray(body), dtype=torch.uint8)
    cut = len(tokens) * 9 // 10
    return tokens[:cut], tokens[cut:]


def batch(tokens, generator, count, length, device):
    starts = torch.randint(len(tokens) - length, (count,), generator=generator)
    window = tokens[starts[:, None] + torch.arange(length + 1)].to(device, torch.long)
    return window[:, :-1], window[:, 1:]
