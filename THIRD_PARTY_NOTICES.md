# Third-party notices

faceloop is free software under the GNU General Public License, version 3
or (at your option) any later version (`LICENSE`). It contains the
third-party code below, each under its own licence, all of which allow it to
be combined under GPL-3. Each file named here says where it comes from.

## Included unchanged

| Files | What | Copyright | Licence |
|---|---|---|---|
| `faceloop/native/EEDI2.cpp` | EEDI2, VapourSynth version (HomeOfVapourSynthEvolution/VapourSynth-EEDI2, commit 36be83a) | Kevin Stone; VapourSynth port by HolyWu | GPL-2.0-or-later (`faceloop/native/LICENSE-GPL-2.txt`) |
| `faceloop/native/nnedi3.cpp`, `simd_neon.c` | NNEDI3, VapourSynth version (dubhater/vapoursynth-nnedi3, commit 82993ff) | Kevin Stone; VapourSynth port by dubhater | GPL-2.0-or-later (`faceloop/native/LICENSE-GPL-2.txt`) |
| `faceloop/native/VapourSynth.h` | VapourSynth API header | Copyright (c) 2012-2017 Fredrik Mellbin | LGPL-2.1-or-later (`LICENSES/LGPL-2.1.txt`) |
| `faceloop/native/cpufeatures.h` | VapourSynth CPU-features header | Copyright (c) 2012-2013 Fredrik Mellbin | LGPL-2.1-or-later (`LICENSES/LGPL-2.1.txt`) |
| `faceloop/native/VSHelper.h` | VapourSynth helper header | Copyright (c) 2012-2015 Fredrik Mellbin | WTFPL v2 (in the file) |
| `faceloop/native/hqx/` | hqx (grom358/hqx, commit a1c7d41) | Maxim Stepin; C version by Cameron Zemek and Francois Gannaz | LGPL-2.1-or-later (`faceloop/native/hqx/COPYING`) |

The shims beside them (`eedi2_shim.cpp`, `nnedi3_shim.cpp`, `hqx_shim.cpp`)
are under the same licence as the code they include.

## Rewritten here from the authors' code

| File | What | Copyright | Licence |
|---|---|---|---|
| `faceloop/pixelart.py` | xBR-lv2 (libretro/slang-shaders, commit 02bf134) | Copyright (C) 2011-2022 Hyllian | MIT (below) |
| `faceloop/retro.py` | Super-xBR (same commit) | Copyright (c) 2015 Hyllian | MIT (below) |
| `faceloop/retro.py` | ScaleFX (same commit) | Copyright (c) 2016 Sp00kyFox | MIT (below) |
| `faceloop/retro.py` | 2xSaI, Super 2xSaI, Super Eagle, from ScummVM's `graphics/scaler/sai.cpp` | Derek Liauw Kie Fa; The ScummVM Team | GPL-3.0-or-later (`LICENSE`) |
| `faceloop/edi.py` | MMPX, from the authors' C++ reference | Copyright 2020 Morgan McGuire & Mara Gagiu | MIT (below) |
| `faceloop/dpid.py` | DPID, from the authors' CUDA reference (mergian/dpid, commit dba8288) | Copyright (c) 2016 Nicolas Weber and Sandra C. Amend / GCC / TU-Darmstadt | BSD 3-Clause (below) |
| `faceloop/models/irn.py` | IRN network (pkuxmq/Invertible-Image-Rescaling, commit 0ebe8f9) and SAIN's block (yang-jin-hai/SAIN, commit e361d7a) | their authors | Apache-2.0 (`LICENSES/Apache-2.0.txt`) |
| `faceloop/models/basicvsr.py` | BasicVSR and SPyNet, with OpenMMLab's layer names (open-mmlab/mmagic) and BasicSR's maths (XPixelGroup/BasicSR) | OpenMMLab; the BasicSR authors | Apache-2.0 (`LICENSES/Apache-2.0.txt`) |

Changes made (Apache-2.0, section 4b): `irn.py` and `basicvsr.py` are
rewritten for faceloop, keeping the upstream module names so released
weights load unchanged, with training-only parts left out. The other files
above are translations of the upstream code to PyTorch tensor operations;
each file's own notes say what differs.

Scale2x/Scale3x, DCCI, NEDI, ICBI and perceptual downscaling are written
from their published descriptions, not from code.

## Downloaded at first use, not included

AI model weights are downloaded from their official sources the first time
they are used and stay under their own licences: waifu2x and Real-CUGAN
(ncnn models by nihui, MIT), Real-ESRGAN (BSD 3-Clause), BasicVSR (OpenMMLab,
Apache-2.0), SAIN (Apache-2.0), GFPGAN 1.4 (TencentARC, Apache-2.0, with
parts derived from NVIDIA's StyleGAN2 and DFDNet under their own terms),
CodeFormer (S-Lab License 1.0), the RetinaFace and ParseNet weights from
facexlib (MIT), and Philip Hofmann's (Phips) SPAN and
RealPLKSR models (CC BY 4.0, which asks for credit where work made with them
is shown: see `CREDITS.md`). IRN and HAT weights are downloaded by hand from
the authors' links. The nnedi3 weights file comes from the same commit as
nnedi3 (GPL-2.0-or-later).

## MIT licence

Applies to xBR-lv2, Super-xBR, ScaleFX and MMPX, each with its own copyright
line above.

```
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## BSD 3-Clause licence

Applies to DPID.

```
Copyright (c) 2016 Nicolas Weber and Sandra C. Amend / GCC / TU-Darmstadt
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice,
   this list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived from
   this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.
```
