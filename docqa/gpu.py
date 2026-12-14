"""Exercise the GPU encoder, fused per-row audit, and a separate restore launch."""

import ctypes as C
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parents[1] / "kernels"
SEED = 20261208


def verify():
    from .nvrtc import Compiler

    words = np.arange(65536, dtype=np.uint16)
    rng = np.random.default_rng(SEED)
    inputs = [words.reshape(-1, 128), rng.permutation(words).reshape(-1, 128)]
    base = (np.arange(256, dtype=np.uint16) % 241)[:, None]
    sf = rng.integers(0, 128, (256, 128), dtype=np.uint16) | (
        rng.integers(0, 2, (256, 128), dtype=np.uint16) << 15
    )
    for bits in (2, 3, 4):
        inputs.append(
            ((base + np.arange(128, dtype=np.uint16)[None, :] % (1 << bits)) << 7) | sf
        )
    data = np.concatenate(inputs).reshape(-1, 256, 128)
    npage, nrow, _ = data.shape
    source = torch.from_numpy(data.view(np.int16)).to("cuda")
    pointers = torch.tensor(
        [p.data_ptr() for p in source], dtype=torch.int64, device="cuda"
    )
    formats = torch.empty((npage, nrow), dtype=torch.int32, device="cuda")
    sizes = torch.empty_like(formats)
    errors = torch.zeros(1, dtype=torch.int32, device="cuda")
    compiler = Compiler()
    kernels = compiler.compile(
        "\n".join(
            (HERE / path).read_text()
            for path in ["consumer.cu", "arena.cu", "fused.cu"]
        ),
        ["measure_pages", "pack_pages", "restore", "attend_paged", "merge"],
    )
    grid, block = ((npage * nrow + 7) // 8, 1, 1), (256, 1, 1)
    common = [C.c_int(npage), C.c_int(nrow)]
    compiler.launch(
        kernels["measure_pages"], grid, block, [pointers, sizes, formats, *common]
    )
    ends = sizes.cumsum(dim=1, dtype=torch.int32)
    pages = [
        torch.empty(nrow * 8 + n, dtype=torch.uint8, device="cuda")
        for n in ends[:, -1].tolist()
    ]
    dst = torch.tensor(
        [page.data_ptr() for page in pages], dtype=torch.int64, device="cuda"
    )
    compiler.launch(
        kernels["pack_pages"],
        grid,
        block,
        [pointers, ends, formats, dst, errors, *common],
    )
    restored = torch.empty_like(source)
    for page, dest in zip(pages, restored):
        compiler.launch(
            kernels["restore"],
            ((nrow * 128 + 255) // 256, 1, 1),
            block,
            [page[nrow * 8 :], page, dest, C.c_int(nrow)],
        )
    mismatch = int(torch.count_nonzero(restored != source))
    bits, counts = torch.unique(formats >> 8, return_counts=True)
    summary = dict(
        seed=SEED,
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        words=int(source.numel()),
        distinct_bf16_patterns=65536,
        mode_rows=dict(zip(bits.tolist(), counts.tolist())),
        device_inline_mismatches=errors.item(),
        standalone_mismatches=mismatch,
    )
    if set(bits.tolist()) != {2, 3, 4, 8} or errors.item() or mismatch:
        raise RuntimeError(summary)
    print(summary)
    mixed_pages(compiler, kernels)


def mixed_pages(compiler, kernels):
    # Two KV pages are compact. One is raw and the last is a writable tail.
    torch.manual_seed(SEED)
    device = "cuda"
    raw = torch.randn(4, 256, 128, device=device, dtype=torch.bfloat16)
    raw[:2].abs_().clamp_(0.25, 1)

    def pointers(ts):
        return torch.tensor(
            [v.data_ptr() if v is not None else 0 for v in ts],
            device=device,
            dtype=torch.int64,
        )

    sizes = torch.empty((2, 256), device=device, dtype=torch.int32)
    formats = torch.empty_like(sizes)
    shape = [C.c_int(2), C.c_int(256)]
    src = pointers(raw[:2])
    compiler.launch(
        kernels["measure_pages"], (64, 1, 1), (256, 1, 1), [src, sizes, formats, *shape]
    )
    ends = sizes.cumsum(dim=1, dtype=torch.int32)
    pages = [
        torch.empty(2048 + n, dtype=torch.uint8, device=device)
        for n in ends[:, -1].tolist()
    ]
    dst = pointers(pages)
    errors = torch.zeros(1, dtype=torch.int32, device=device)
    compiler.launch(
        kernels["pack_pages"],
        (64, 1, 1),
        (256, 1, 1),
        [src, ends, formats, dst, errors, *shape],
    )
    if errors.item():
        raise ValueError("mixed page audit")
    query = torch.randn((16, 128), device=device, dtype=torch.bfloat16)

    def attend(length, mixed):
        payload = (
            pointers([p[2048:] for p in pages] + list(raw[2:]))
            if mixed
            else pointers(raw)
        )
        desc = pointers(pages + [None] * 2 if mixed else [None] * 4)
        chunks = (length + 31) // 32
        a = torch.empty((chunks, 16, 128), device=device)
        m = torch.empty((chunks, 16, 2), device=device)
        out = torch.empty_like(query, dtype=torch.float32)
        compiler.launch(
            kernels["attend_paged"],
            (8, chunks, 1),
            (32, 1, 1),
            [
                payload,
                desc,
                query,
                a,
                m,
                C.c_int(length),
                C.c_int(8),
                C.c_int(2),
                C.c_float(128**-0.5),
            ],
        )
        compiler.launch(
            kernels["merge"],
            (16, 1, 1),
            (128, 1, 1),
            [a, m, out, C.c_int(chunks), C.c_int(16)],
        )
        return out

    for n in (15, 16, 17, 31, 32, 33, 63, 64):
        torch.testing.assert_close(attend(n, True), attend(n, False), rtol=0, atol=0)
    before = attend(63, True)
    raw[3].view(2, 16, 8, 128)[:, 15].fill_(10)
    torch.testing.assert_close(before, attend(63, True), rtol=0, atol=0)
    print(
        "Mixed-page attention matched at eight lengths. Masked tail invariant passed."
    )


if __name__ == "__main__":
    verify()
