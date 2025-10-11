# immich_uploader.py
# ComfyUI custom node: Upload images or files (e.g., videos) to Immich, optionally into an album.
# Requirements: requests, pillow (PIL). ComfyUI ships with PIL; if not, pip install pillow/requests in your embed env.

import io
import os
import json
import time
import uuid
import tempfile
from datetime import datetime
from typing import List, Tuple, Optional

import requests
import numpy as np
from PIL import Image

# ComfyUI runtime helpers (available in the node environment)
try:
    import folder_paths
except Exception:
    folder_paths = None

IMMICH_DEFAULT_BASE = "http://127.0.0.1:2283/api"

def _now_iso():
    # Immich examples accept naive datetimes; ISO format string works fine.
    return datetime.now().isoformat()

def _headers(api_key: str):
    return {
        "Accept": "application/json",
        "x-api-key": api_key,
    }

def _ensure_base(base_url: str) -> str:
    base_url = base_url.strip().rstrip("/")
    # Allow either http://host:port or http://host:port/api; we normalize to .../api
    if not base_url.endswith("/api"):
        base_url = base_url + "/api"
    return base_url

def _upload_one_file(base_url: str, api_key: str, path: str) -> Tuple[str, bool]:
    """
    Upload a single file path to Immich.
    Returns: (asset_id, is_duplicate)
    """
    stats = os.stat(path)
    data = {
        "deviceAssetId": f"{os.path.basename(path)}-{int(stats.st_mtime)}",
        "deviceId": "comfyui",
        "fileCreatedAt": datetime.fromtimestamp(stats.st_mtime).isoformat(),
        "fileModifiedAt": datetime.fromtimestamp(stats.st_mtime).isoformat(),
        "isFavorite": "false",
    }
    with open(path, "rb") as fh:
        files = {"assetData": fh}
        resp = requests.post(f"{base_url}/assets", headers=_headers(api_key), data=data, files=files, timeout=120)
    resp.raise_for_status()
    j = resp.json()
    return j["id"], bool(j.get("duplicate", False))

def _get_or_create_album(base_url: str, api_key: str, album_id: Optional[str], album_name: Optional[str]) -> Optional[str]:
    """
    If album_id is provided, return it.
    Else if album_name is provided, try to find by exact title; create if not present.
    Return album id or None.
    """
    if album_id:
        return album_id

    if not album_name:
        return None

    # Find existing albums and match by title
    r = requests.get(f"{base_url}/albums", headers=_headers(api_key), timeout=30)
    r.raise_for_status()
    albums = r.json()
    for a in albums:
        # Immich JSON typically uses 'id' and 'albumName' or 'title' depending on version;
        # align with current docs where the CLI uses "album-name" and API returns 'albumName'.
        title = a.get("albumName") or a.get("title")
        if title and title.strip().lower() == album_name.strip().lower():
            return a["id"]

    # Create if not found
    body = {
        "albumName": album_name,
        # Optional fields you could add: "description", "albumThumbnailAssetId", etc.
    }
    r2 = requests.post(f"{base_url}/albums", headers=_headers(api_key), json=body, timeout=30)
    r2.raise_for_status()
    return r2.json()["id"]

def _add_assets_to_album(base_url: str, api_key: str, album_id: str, asset_ids: List[str]) -> None:
    # Per discussions/docs: PUT /api/albums/{id}/assets with {"ids": [uuid, ...]}
    # Some versions also accept {"assetIds":[...]} but current accepted body uses "ids".
    body = {"ids": asset_ids}
    r = requests.put(f"{base_url}/albums/{album_id}/assets", headers=_headers(api_key), json=body, timeout=60)
    r.raise_for_status()

def _tensor_to_pil_list(tensor) -> List[Image.Image]:
    """
    ComfyUI IMAGE is a (B,H,W,C) float32 0..1 tensor (numpy) typically.
    We convert each batch item to PIL.
    """
    if tensor is None:
        return []

    # ComfyUI often gives a list-like np array with shape [N, H, W, C]
    arr = tensor
    if hasattr(tensor, "numpy"):
        arr = tensor.numpy()

    # Ensure float in [0,1]
    if arr.dtype != np.float32 and arr.dtype != np.float64:
        arr = arr.astype(np.float32)

    imgs = []
    for i in range(arr.shape[0]):
        item = (arr[i] * 255.0).clip(0, 255).astype(np.uint8)
        if item.shape[-1] == 1:
            item = np.repeat(item, 3, axis=-1)
        imgs.append(Image.fromarray(item))
    return imgs

class ImmichUpload:
    """
    Node: Upload images from the graph (IMAGE) and/or arbitrary file paths (STRING, newline-separated) to Immich.
    Optionally add to an album (by ID or by Name).
    """

    NODE_NAME = "Immich Upload (Image/File)"
    CATEGORY = "Save/Network"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("asset_ids_json",)
    FUNCTION = "upload"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "base_url": ("STRING", {"default": IMMICH_DEFAULT_BASE, "multiline": False}),
                "api_key": ("STRING", {"default": os.environ.get("IMMICH_API_KEY", ""), "multiline": False}),
            },
            "optional": {
                "images": ("IMAGE",),
                "save_image_format": (["png", "jpeg", "webp"], {"default": "png"}),
                "save_quality": ("INT", {"default": 95, "min": 1, "max": 100}),
                "file_paths": ("STRING", {"default": "", "multiline": True, "placeholder": "Optional: one path per line (e.g., video files)"}),
                "album_id": ("STRING", {"default": ""}),
                "album_name": ("STRING", {"default": ""}),
            }
        }

    def upload(self, base_url: str, api_key: str, images=None, save_image_format="png", save_quality=95,
               file_paths: str = "", album_id: str = "", album_name: str = ""):

        if not api_key.strip():
            raise ValueError("Immich API key is required (set it in the node or IMMICH_API_KEY env var).")

        base_url = _ensure_base(base_url)
        asset_ids: List[str] = []

        # 1) Upload IMAGE tensor(s) if provided
        if images is not None:
            pil_imgs = _tensor_to_pil_list(images)
            for idx, img in enumerate(pil_imgs):
                with tempfile.NamedTemporaryFile(suffix=f".{save_image_format}", delete=False) as tmp:
                    tmp_path = tmp.name
                try:
                    save_kwargs = {}
                    if save_image_format.lower() in ("jpeg", "webp"):
                        save_kwargs["quality"] = int(save_quality)
                    img.save(tmp_path, format=save_image_format.upper(), **save_kwargs)
                    aid, dup = _upload_one_file(base_url, api_key, tmp_path)
                    asset_ids.append(aid)
                finally:
                    try:
                        os.remove(tmp_path)
                    except Exception:
                        pass

        # 2) Upload arbitrary files (e.g., videos) by path(s)
        if file_paths.strip():
            for raw in file_paths.strip().splitlines():
                p = raw.strip().strip('"').strip("'")
                if not p:
                    continue
                if not os.path.isfile(p):
                    raise FileNotFoundError(f"File not found: {p}")
                aid, dup = _upload_one_file(base_url, api_key, p)
                asset_ids.append(aid)

        # 3) Optionally add to album
        target_album_id = _get_or_create_album(base_url, api_key, album_id.strip() or None, album_name.strip() or None)
        if target_album_id and asset_ids:
            _add_assets_to_album(base_url, api_key, target_album_id, asset_ids)

        return (json.dumps({"asset_ids": asset_ids, "album_id": target_album_id or None}),)

# Node registration
NODE_CLASS_MAPPINGS = {
    "ImmichUpload": ImmichUpload,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "ImmichUpload": ImmichUpload.NODE_NAME,
}
