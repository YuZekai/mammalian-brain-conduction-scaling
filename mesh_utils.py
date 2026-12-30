"""Shared cortical surface GIFTI mesh utilities (no plotting dependencies)."""
import base64
import xml.etree.ElementTree as ET
import zlib
import numpy as np


def vertices(path):
    """Load 3D vertex coordinates (N x 3 float64) from a GIFTI (.gii) surface file."""
    arr = ET.parse(path).getroot().find(".//DataArray")
    raw = base64.b64decode(arr.find("Data").text)
    if "GZip" in arr.attrib.get("Encoding", ""):
        raw = zlib.decompress(raw)
    return np.frombuffer(raw, dtype=np.float32).reshape(-1, 3).astype(float)
