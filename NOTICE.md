# Third-Party Notices

This repository (`basalt-mixed-gpu`) contains standalone patch generators, custom Ampere fallback CUDA/PTX kernels, configuration templates, documentation, and benchmark scripts. It does **not** redistribute upstream `basalt` source trees, compiled binaries, or model weights.

## Upstream Engine

- **Project:** `basalt` (`jesdga/basalt`)
- **URL:** https://github.com/jesdga/basalt
- **Pinned Tag:** `v0.10.0`
- **Pinned Commit:** `a4cfc94f798402d9895a55a68fdd3fafcc6ec429`
- **License:** MIT License (`Copyright (c) 2026 Jesús Gulfo`)
- Users clone upstream `basalt` directly and apply the patch script locally. If you redistribute patched binaries or derived source files based on upstream `basalt`, retain the upstream MIT copyright and permission notice below.

```text
MIT License

Copyright (c) 2026 Jesús Gulfo

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Referenced Model Release

- **Model:** Meta Muse Glimmer 1.5 30B (Apache-2.0)
- **Basalt Pack:** `jesdga/Muse-Glimmer-1.5-Basalt` (https://huggingface.co/jesdga/Muse-Glimmer-1.5-Basalt)
- Model weights are downloaded separately from their official distributors and remain governed by their respective licenses.
