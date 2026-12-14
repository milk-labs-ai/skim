# Attribution and changes

Milk Labs prepared Skim 0.5 from the supplied R2a W4 derivative of [CohereLabs/cohere-transcribe-2.0-nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano/tree/5c711e69110b7a9759876fe2e1ad4d831ab7bdc8). The upstream model lists Apache License 2.0. A copy is included in LICENSE.txt. Cohere is credited as the upstream developer. This is an independent derivative.

The supplied checkpoint uses 4-bit weight quantization. Milk Labs packaged the frozen weights with reversible storage, confidence-gated decoding, and a local Python API and CLI. The name and wrapper changed from P9 Compact. The stored weight payload is unchanged. The optional larger-model fallback is excluded.

## License and third-party materials

Copyright 2026 Milk Labs

Milk Labs licenses its contributions under the Apache License, Version 2.0. The full terms are in [LICENSE.txt](LICENSE.txt). Preserve the upstream attribution and applicable notices when redistributing.

Quadrillion supplied the R2a quantization and portions of the inference code. Any separate rights in these materials remain with their respective owners. The Milk Labs license covers only rights Milk Labs can grant.

## Changes to supplied files

The runtime uses local processor and alignment files. The adapted loader retains the packed weight operations and first-pass scoring. The legacy sampling decoder and standalone command were removed. Skim selects its second pass in `policy.py`. The quantization configuration omits an earlier backbone score and size estimate. The restored checkpoint SHA-256 is `e5ba143436c383e74c59c1af4a2a669aa8d52f0e46c7b55a2abcf424793a9821`.

Version 0.5.1 packages the loader with a pinned Hub download, direct SafeTensors loading, optional encoder weight caching and a command-line interface. Tensor names, element types, shapes and values are unchanged.

Version 0.5.2 adds a Transformers pipeline, waveform inputs and a synthetic audio sample. Milk Labs generated the example sentence with Flite's CMU US SLT voice. The package contains only the rendered speech. The underlying model and decoding policy are unchanged.
