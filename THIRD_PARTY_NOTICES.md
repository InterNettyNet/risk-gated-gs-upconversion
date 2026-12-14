# Third-party notices

## Practical-RIFE (gsfru/rife_ifnet.py)

<https://github.com/hzwer/Practical-RIFE> — IFNet of the v4.25 release, with the warp import replaced by an
equivalent local function.

MIT License

Copyright (c) 2021 hzwer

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

## Data

- Neural 3D Video (Li et al., CVPR 2022): CC BY-NC 4.0. The images in `paper/fig/` are rendered from it and may be
  used for non-commercial purposes only.
- ULB ChocoFountainBxl (Bonatto, Fachada, Teratani, Lafruit; Zenodo, doi:10.5281/zenodo.5960227): CC BY 4.0. Only
  numbers derived from it are included. As its terms ask, publications using it also cite A. Schenkel, D. Bonatto,
  S. Fachada, H.-L. Guillaume, G. Lafruit, "Natural Scenes Datasets for Exploration in 6DOF Navigation," IC3D 2018,
  doi:10.1109/IC3D.2018.8657865.

## Libraries (dependencies, not included)

gsplat (Apache-2.0), PyTorch (BSD-3-Clause), NumPy (BSD-3-Clause), Pillow (MIT-CMU), FFmpeg/x265 (GPL, called as an
external program).
`extra/single_camera/` also uses imageio (BSD-2-Clause) and torchvision with its RAFT optical-flow weights
(BSD-3-Clause, downloaded at run time), and SciPy (BSD-3-Clause).
