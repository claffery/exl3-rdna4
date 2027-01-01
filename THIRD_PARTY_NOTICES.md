# Third-Party Notices and Upstream Attribution

## ExLlamaV3

- **Project:** ExLlamaV3 (`https://github.com/turboderp-org/exllamav3`)
- **Pinned Version / Commit:** `v1.7.1` (`0ae901ba08387d3b5d4237af0bd2d798ad75d22c`)
- **License:** MIT License
- **Copyright:** Copyright (c) 2025 Turboderp

`exl3-rdna4` does **not** redistribute a modified copy of the upstream ExLlamaV3 source tree. Instead, it distributes unified diff patch files (`patches/0001..0013`) intended to be applied to a clean upstream ExLlamaV3 checkout at the pinned commit, alongside independent Python engine modules (`src/exl3_rdna4/`), build helpers (`scripts/`), benchmarks (`benchmarks/`), and tests (`tests/`).

### Upstream ExLlamaV3 License Text

```text
MIT License

Copyright (c) 2025 Turboderp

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

## Third-Party Dependencies

The following dependencies are declared in `pyproject.toml` and are installed separately via package managers. They are **not** redistributed within this repository.

| Package | License |
|---------|---------|
| numpy   | BSD-3-Clause |
| torch   | BSD-3-Clause |
| safetensors | Apache-2.0 |
| tokenizers | Apache-2.0 |
| ninja   | Apache-2.0 |
| pytest  | MIT |
