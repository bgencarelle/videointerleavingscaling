# Credits

The image processing in this work runs on faceloop, built on the
open-source tools, models and algorithms below. With thanks to their authors.

The first section is the one that must be credited wherever work made with
those models is shown (CC BY 4.0); a link to a page carrying this list is
enough. The rest is thanks. The same list is published as a web page.

## AI upscaling models (CC BY 4.0)

Philip Hofmann (Phips), trained models, used unchanged, licensed under
[Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/):

- [4xSPAN_pretrains](https://huggingface.co/Phips/4xSPAN_pretrains)
- [2xNomosUni_span_multijpg](https://huggingface.co/Phips/2xNomosUni_span_multijpg),
  [4xNomosUni_span_multijpg](https://huggingface.co/Phips/4xNomosUni_span_multijpg)
- [4xNomosWebPhoto_RealPLKSR](https://huggingface.co/Phips/4xNomosWebPhoto_RealPLKSR)
- [4xNomos2_realplksr_dysample](https://huggingface.co/Phips/4xNomos2_realplksr_dysample)
- [4xArtFaces_realplksr_dysample](https://huggingface.co/Phips/4xArtFaces_realplksr_dysample)

## Other AI models

- waifu2x: nagadomi; ncnn models by nihui
- Real-CUGAN: bilibili AI Lab; ncnn models by nihui
- Real-ESRGAN: Xintao Wang et al.
- BasicVSR: Kelvin C.K. Chan, Xintao Wang, Ke Yu, Chao Dong, Chen Change Loy; weights from OpenMMLab
- IRN, Invertible Image Rescaling: Mingqing Xiao et al.
- SAIN: Jinhai Yang et al.
- GFPGAN: Xintao Wang, Yu Li, Honglun Zhang, Ying Shan (Tencent ARC)
- CodeFormer: Shangchen Zhou, Kelvin C.K. Chan, Chongyi Li, Chen Change Loy (S-Lab, NTU)
- facexlib (face finding, parsing, pasting): Xintao Wang et al.
- spandrel (model loading) and spandrel_extra_arches: the chaiNNer team

## Scalers and filters

- NNEDI3, EEDI2: Kevin Stone; VapourSynth versions by dubhater and HolyWu
- hqx: Maxim Stepin; C version by Cameron Zemek and Francois Gannaz
- xBR, Super-xBR: Hyllian
- ScaleFX: Sp00kyFox
- MMPX: Morgan McGuire and Mara Gagiu
- 2xSaI, Super 2xSaI, Super Eagle: Derek Liauw Kie Fa; as in ScummVM
- Scale2x, Scale3x: Andrea Mazzoleni
- DPID: Nicolas Weber, Michael Waechter, Sandra C. Amend, Stefan Guthe, Michael Goesele
- DCCI: Dengwen Zhou, Xiaoliu Shen, Weiming Dong
- NEDI: Xin Li and Michael T. Orchard
- ICBI: Andrea Giachetti and Nicola Asuni
- Perceptual downscaling: A. Cengiz Öztireli and Markus Gross

## Codecs and libraries

- FFmpeg, with x264, libvpx, SVT-AV1 and dav1d; through PyAV
- libwebp, OpenJPEG, libavif, libtiff; through Pillow
- PyTorch

Software licences: `LICENSE` and `THIRD_PARTY_NOTICES.md`.
