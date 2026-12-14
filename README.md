# Quality-constrained document QA

Research artifact for Han Yijun’s MSc dissertation at The Hong Kong Polytechnic University, *Quality-Constrained Resource Optimization for Multimodal Inference: Exact State Representation, Workload-Aware Execution, and Capacity–Service Trade-offs* (2026).

![Visual reuse, reversible page storage and a separate service study](figures/overview.svg)

Which work can a document reader skip, and when is exact KV packing worth its cost? The artifact separates reusable visual features from private language state, checks reversible BF16 storage inside attention, and estimates service under explicit deadlines.

| Frozen comparison | Observation |
|---|---|
| 116 questions on full slide decks | Mean time fell from 1.888 to 1.431 s versus native Transformers. Raw with reuse averaged 1.412 s. |
| 108 PDF questions with optimized prefill | Packing saved 20.54% of endpoint KV and workspace. The mean sampled board peak fell only 0.56% and mean time to first token rose 6.44%. |
| 32 fixed-length arrival traces | The two-lane candidate used 17.31–20.07% less physical slab space and delivered 2.54–3.18% lower deadline goodput than three Raw controls. |
| 20 natural slide traces | At 630.08 MiB mean peak lanes rose from 1.0 to 1.9. Correct timely answers fell from 0.423 to 0.388 per second. |

## Run locally

Use a clean CPython 3.12 environment at the repository root. Offline analysis requires no GPU or document collection. Installation uses the Python package index or equivalent cached wheels.

```sh
python -m pip install -r requirements.txt
python -m docqa verify
python -m docqa fixed
python -m unittest discover -s tests
```

[Reproduction guide](REPRODUCIBILITY.md) covers each panel, original hardware, an optional Windows GPU test and figure generation. The GPU test uses a separate PyTorch environment.

## Contents and scope

- `reference/` contains de-identified records, run settings and checksummed reference intervals.
- `docqa/` contains estimators, the visual cache wrapper, the restricted numerical executor, slab accounting and the CUDA bridge.
- `kernels/` contains the paged consumer, arena encoder and fused prefill kernels. `tests/` covers the CPU checks.
- `render_figures.py` builds the SVGs in `figures/` and matching vector PDFs.

The archive supports statistical replay and component verification. Full checkpoint training, the multimodal serving harness and the complete historical comparison engines are outside this release. The measured configurations have different arithmetic and scheduling contracts. No general performance ranking follows from these panels.

## Citation and access

Cite Han Yijun (2026), MSc in Information Technology, The Hong Kong Polytechnic University. See [CITATION.cff](CITATION.cff) and dissertation Appendix D for tag `v1.0.0-thesis`. The dissertation is distributed separately. This is a private research deposit. [Rights notice](LICENSE).
