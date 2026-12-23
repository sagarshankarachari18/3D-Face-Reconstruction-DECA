
# 3D Face Reconstruction from a Single 2D Image

## 1. Introduction

This project was completed as part of the Computer Vision course in the Master's programme in Computer Systems at Riga Technical University.

The objective was to reconstruct 3D facial geometry from individual 2D photographs using an existing deep learning method.

## 2. Selected Method

I selected DECA (Detailed Expression Capture and Animation) because it reconstructs facial shape, expression and fine geometric details from a single image. It also provides 3D meshes in OBJ format, which can be visualised from different viewpoints.

Original repository:
https://github.com/yfeng95/DECA

Repository commit:
a11554ae2a2b0f3998cf1fa94dd4db03babb34a2

No neural network was trained from scratch.

## 3. Environment

The implementation was executed using Google Colab with GPU acceleration.

- Hardware: NVIDIA Tesla T4 (15 GB GPU memory)
- Environment manager: Micromamba
- Isolated Python environment: Python 3.10
- Configured PyTorch version: 2.4.1
- Configured PyTorch3D version: 0.7.8
- Configured CUDA runtime: 12.1
- Kornia: 0.6.9
- FLAME model: FLAME 2020
- Visualisation: Trimesh and Plotly

The installed package versions and hardware information are recorded in environment_info.txt.

## 4. Installation and Configuration

The original DECA repository was cloned using:

```bash
git clone https://github.com/yfeng95/DECA.git
cd DECA
git checkout a11554ae2a2b0f3998cf1fa94dd4db03babb34a2
```

The complete environment installation commands are provided in the Google Colab notebook included in this repository.

Two external model files are required:

- generic_model.pkl
- deca_model.tar

The FLAME 2020 model can be obtained from:
https://flame.is.tue.mpg.de/

The pretrained DECA checkpoint can be obtained using the download link provided in the original repository's fetch_data.sh script.

Both files must be placed inside the DECA/data directory.

These external assets and the original software are not redistributed in this repository.

## 5. Compatibility Changes

Some of the original dependencies were incompatible with the newer Colab environment.

To resolve these issues:

- A separate Python 3.10 environment was created.
- PyTorch3D was configured for mesh rendering.
- Kornia 0.6.9 was used instead of the original 0.4.0 version.
- The facial landmark detector was updated to use the current Face Alignment API.

In decalib/datasets/detectors.py, the landmark type was changed from LandmarksType._2D to LandmarksType.TWO_D.

This modification resolves an API compatibility error without changing the neural network architecture.

## 6. Input Preparation

Two photographs of myself were taken during the same session:

- Frontal photograph
- Profile photograph at approximately 90 degrees

The photographs were taken against a neutral background with a neutral facial expression.

The original images were retained separately. Input copies were prepared by correcting EXIF orientation, converting them to RGB and saving them as JPEG images.

No manual cropping or resizing was performed. DECA automatically detected and cropped the facial region.

The input images were saved as:

    inputs/frontal.jpg
    inputs/profile.jpg

The original photographs are submitted separately through ORTUS.

## 7. Execution

The frontal and profile photographs were processed independently using the DECA reconstruction script.

After configuring the environment, the frontal reconstruction was executed using:

```bash
python demos/demo_reconstruct.py \
  -i inputs/frontal.jpg \
  -s results/frontal \
  --device cuda \
  --rasterizer_type pytorch3d \
  --render_orig False \
  --useTex False \
  --saveObj True \
  --saveDepth True \
  --saveImages True
```

The profile reconstruction was executed using:

```bash
python demos/demo_reconstruct.py \
  -i inputs/profile.jpg \
  -s results/profile \
  --device cuda \
  --rasterizer_type pytorch3d \
  --render_orig False \
  --useTex False \
  --saveObj True \
  --saveDepth True \
  --saveImages True
```

The notebook runs these commands through the configured Micromamba environment.

Both reconstructions were successful and were saved separately. The photographs were not combined into a single model.

## 8. Reconstruction Results

The implementation generated coarse meshes, detailed meshes, facial landmarks, depth maps and surface normal maps.

The main detailed 3D meshes were saved at:

    results/frontal/frontal/frontal_detail.obj
    results/profile/profile/profile_detail.obj

### Frontal Input - View 1

![Frontal View 1](screenshots/frontal_view_1.png)

### Frontal Input - View 2

![Frontal View 2](screenshots/frontal_view_2.png)

### Profile Input - View 1

![Profile View 1](screenshots/profile_view_1.png)

### Profile Input - View 2

![Profile View 2](screenshots/profile_view_2.png)

## 9. Analysis

The frontal reconstruction preserved the overall facial structure, including the relative positions of the eyes, nose, mouth and jaw. The reconstructed mouth appeared slightly more open than in the original photograph.

The profile reconstruction captured the general side contour of the face, particularly the nose and chin. However, the opposite side of the face was not visible, and its geometry had to be predicted by the model.

Both reconstructed faces appeared smoother than the original photographs. Facial hair was not explicitly reconstructed, potentially affecting the estimated jaw and chin geometry.

The profile input included more non-visible facial landmarks due to the side-facing pose, whereas most facial features were visible in the frontal photograph.

## 10. Limitations and Validation

DECA estimates 3D geometry from a single 2D image. Consequently, regions that were not visible in the input depend on learned facial shape predictions.

A visually realistic reconstruction does not prove that the physical dimensions are accurate. No millimetre-level accuracy is claimed because an independent geometric reference was not available.

One possible validation method would be to take an additional photograph from a 45-degree viewing angle and compare its facial contour and landmark positions with the reconstructed model rendered from the corresponding viewpoint.

## 11. Conclusion

Both frontal and profile face reconstructions were successfully generated using DECA.

This assignment provided practical experience in configuring a research implementation, resolving software compatibility issues, preparing input photographs, generating 3D facial meshes and evaluating the limitations of single-image reconstruction.

## 12. References and AI Assistance

1. Feng et al. (2021). Learning an Animatable Detailed 3D Face Model from In-The-Wild Images. SIGGRAPH 2021.
   https://arxiv.org/abs/2012.04012

2. Official DECA GitHub repository.
   https://github.com/yfeng95/DECA

3. FLAME facial model.
   https://flame.is.tue.mpg.de/

4. DECA compatibility discussion.
   https://github.com/yfeng95/DECA/pull/235

5. All primary work in this project-including environment setup, debugging, capturing the original photographs, running the reconstruction, and writing the documentation—was completed independently by me.
6. ChatGPT (OpenAI) was consulted briefly only as a reference for minor syntax checks and debugging ideas.

