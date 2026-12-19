"""Submit the full 512px generation and reference-edit example to a running ComfyUI."""

import io
import json
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image


def run(server="http://127.0.0.1:8188"):
    path = Path(__file__).resolve().parents[1] / "workflows/generate-and-edit.api.json"
    graph = json.loads(path.read_text(encoding="utf-8"))
    data = json.dumps({"prompt": graph}).encode()
    try:
        with urlopen(
            Request(server + "/prompt", data, {"Content-Type": "application/json"}), timeout=30
        ) as response:
            result = json.load(response)
    except HTTPError as error:
        raise RuntimeError(error.read().decode()) from error
    if result["node_errors"]:
        raise RuntimeError(result["node_errors"])
    prompt_id = result["prompt_id"]
    start = time.monotonic()
    while time.monotonic() - start < 3600:
        with urlopen(server + "/history/" + prompt_id, timeout=30) as response:
            entry = json.load(response).get(prompt_id)
        if entry is not None:
            break
        time.sleep(2)
    else:
        raise TimeoutError("ComfyUI workflow timed out")
    if entry["status"]["status_str"] != "success":
        raise RuntimeError(entry["status"]["messages"][-1])
    outputs = []
    for node in ("5", "9"):
        info = entry["outputs"][node]["images"][0]
        with urlopen(server + "/view?" + urlencode(info), timeout=30) as response:
            pixels = np.asarray(Image.open(io.BytesIO(response.read())))
        if pixels.shape != (512, 512, 3) or pixels.std() < 1:
            raise ValueError("Expected a nonuniform 512px RGB image")
        print(info["filename"], pixels.shape, "mean", pixels.mean(), "std", pixels.std())
        outputs.append(pixels)
    if np.array_equal(*outputs):
        raise ValueError("Edit returned an unchanged copy")
    print("Workflow completed in", round(time.monotonic() - start, 1), "seconds")


if __name__ == "__main__":
    run()
