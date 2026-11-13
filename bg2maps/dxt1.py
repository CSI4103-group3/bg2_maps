"""NumPy decoder for BC1/DXT1 compressed texture data.

BG2 EE stores area background pages as DXT1 inside PVR containers (PVRZ).
The decoder is fully vectorized: every 4x4 block in the image is expanded at
once via a palette gather, which keeps large pages (1024x1024) fast.
"""

import numpy as np


def dxt1_decode(data: bytes | np.ndarray, width: int, height: int) -> np.ndarray:
    """Decode DXT1/BC1 data to an RGB uint8 array of shape ``(height, width, 3)``.

    Pixels beyond ``width``/``height`` inside the last partial block are
    discarded. Raises :class:`ValueError` if fewer than the required bytes
    are present.
    """
    blocks_x = (width + 3) // 4
    blocks_y = (height + 3) // 4
    needed = blocks_x * blocks_y * 8
    if isinstance(data, (bytes, bytearray)):
        raw = np.frombuffer(data, dtype=np.uint8)
    else:
        raw = np.ascontiguousarray(np.asarray(data, dtype=np.uint8))
    if raw.size < needed:
        raise ValueError(f"DXT1 data too short: have {raw.size} bytes, need {needed}")
    b = raw[:needed].reshape(blocks_y, blocks_x, 8)

    c0 = b[:, :, 0].astype(np.int32) | (b[:, :, 1].astype(np.int32) << 8)
    c1 = b[:, :, 2].astype(np.int32) | (b[:, :, 3].astype(np.int32) << 8)
    idx = (
        b[:, :, 4].astype(np.uint32)
        | (b[:, :, 5].astype(np.uint32) << 8)
        | (b[:, :, 6].astype(np.uint32) << 16)
        | (b[:, :, 7].astype(np.uint32) << 24)
    )

    def expand565(c: np.ndarray) -> np.ndarray:
        r = ((c >> 11) & 0x1F) << 3
        g = ((c >> 5) & 0x3F) << 2
        b_ = (c & 0x1F) << 3
        return np.stack([r, g, b_], axis=-1)

    col0, col1 = expand565(c0), expand565(c1)
    c0_gt_c1 = (c0 > c1).astype(np.int32)
    # Gradient mode (c0 > c1): six colors; otherwise four colors with index 3 transparent.
    col2 = ((2 * col0 + col1) // 3) * c0_gt_c1[..., None] + ((col0 + col1) // 2) * (1 - c0_gt_c1[..., None])
    col3 = ((col0 + 2 * col1) // 3) * c0_gt_c1[..., None] + np.zeros_like(col0) * (1 - c0_gt_c1[..., None])
    palette = np.stack([col0, col1, col2, col3], axis=-2)  # [by, bx, 4, 3]

    bits = np.arange(0, 32, 2, dtype=np.uint32)  # sixteen 2-bit indices per block
    sel = (idx[:, :, None] >> bits[None, None, :]) & 0x3  # [by, bx, 16]
    pix_block = np.take_along_axis(palette, sel.astype(np.intp)[..., None], axis=2)  # [by, bx, 16, 3]
    # In-block pixel p sits at (lr, lc) = (p // 4, p % 4); interleave the 4x4
    # blocks back into image order.
    out = (
        pix_block.reshape(blocks_y, blocks_x, 4, 4, 3)
        .transpose(0, 2, 1, 3, 4)
        .reshape(blocks_y * 4, blocks_x * 4, 3)
    )
    return np.ascontiguousarray(out[:height, :width].astype(np.uint8))
