
# 3D Face Reconstruction from a Single 2D Image

## 1. Introduction

This practical assignment was carried out as part of my Computer Vision course in the Master's programme in Computer Systems at Riga Technical University.

The main purpose of this assignment was to understand how a 3D facial model can be reconstructed from a single 2D image using an existing reconstruction method. For this experiment, I used two photographs of myself taken from different angles and compared the results obtained from each image.

## 2. Selection of the Method

For this assignment, I chose DECA (Detailed Expression Capture and Animation). I chose this method because it can reconstruct facial shape, expression and surface details from a single photograph.

Another reason for choosing DECA was that it supports exporting the reconstructed face in OBJ format, making it easier to visualise the model from different angles.

Original repository:
https://github.com/yfeng95/DECA

Repository commit:
a11554ae2a2b0f3998cf1fa94dd4db03babb34a2

I used the existing pretrained implementation rather than training a neural network from scratch.

## 3. Working Environment

I carried out the experiment using Google Colab because it provided access to a GPU without requiring additional configuration on my local computer.

The environment was configured as follows:

| Component | Configuration |
|---|---|
| Platform | Google Colab |
| GPU | NVIDIA Tesla T4 |
| GPU memory | 15 GB |
| Environment manager | Micromamba |
| Python | 3.10 |
| PyTorch | 2.4.1 |
| PyTorch3D | 0.7.8 |
| CUDA runtime | 12.1 |
| Kornia | 0.6.9 |
| Facial model | FLAME 2020 |
| Visualisation libraries | Trimesh and Plotly |

Further hardware information and installed package versions are available in the environment_info.txt file.

## 4. Installation and Setup

Initially, I downloaded the original DECA project from GitHub using the following commands:

```bash
git clone https://github.com/yfeng95/DECA.git
cd DECA
git checkout a11554ae2a2b0f3998cf1fa94dd4db03babb34a2
```

Since the default Google Colab environment was newer than the environment originally used by DECA, I created a separate Python environment using Micromamba and installed the required libraries.

The installation commands are included in my Google Colab notebook.

DECA also requires the following external model files:

- generic_model.pkl
- deca_model.tar

I obtained the FLAME 2020 model from the official FLAME website:

https://flame.is.tue.mpg.de/

The pretrained DECA model was downloaded using the link available in the original project's fetch_data.sh script.

Both files were placed inside the data directory of the DECA project.

The original software and external model files are not included in this repository due to their distribution restrictions.

## 5. Problems Faced and Changes Made

During the installation process, I encountered several issues related to missing packages and incompatible library versions.

The main changes made to resolve these problems were:

- Created a separate Python 3.10 environment.
- Configured PyTorch3D for rendering the reconstructed meshes.
- Used Kornia 0.6.9 instead of version 0.4.0 because the original version required an older PyTorch version.
- Updated the facial landmark detector to support the installed Face Alignment library.

One of the errors occurred in the following file:

    decalib/datasets/detectors.py

The original code used:

```python
face_alignment.LandmarksType._2D
```

I changed it to:

```python
face_alignment.LandmarksType.TWO_D
```

This resolved the landmark detection compatibility error. The original neural network architecture was not modified.

After resolving the installation issues, I tested the implementation using an image provided in the original DECA repository before processing my own photographs.

## 6. Input Image Preparation

For this experiment, I took two photographs of myself during the same session:

- Frontal photograph, facing the camera directly.
- Profile photograph, with my head turned approximately 90 degrees.

Both photographs were taken against a plain background with similar lighting conditions and a neutral facial expression.

I kept the original photographs separately. Before running the reconstruction, I corrected the image orientation using EXIF information, converted the images to RGB and saved separate JPEG copies.

No manual cropping or resizing was performed, as DECA automatically detects and crops the facial region.

The prepared images were stored as:

    inputs/frontal.jpg
    inputs/profile.jpg

The original photographs are submitted separately through ORTUS.

## 7. Reconstruction Process

I processed both photographs separately using the existing DECA demonstration script.

### Frontal Photograph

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

### Profile Photograph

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

These commands were executed through the Micromamba environment in Google Colab.

Both photographs produced successful reconstruction results. Since DECA is a single-image reconstruction method, the two photographs were not combined into one model.

## 8. Reconstruction Results

After running the implementation, I obtained the following outputs:

- Coarse facial mesh
- Detailed facial mesh
- Facial landmarks
- Depth map
- Surface normal map
- Reconstruction visualisations

The detailed 3D meshes were saved in the following locations:

    results/frontal/frontal/frontal_detail.obj
    results/profile/profile/profile_detail.obj

I used Trimesh and Plotly to load and visualise the reconstructed meshes from different viewpoints.

### Frontal Input - Front View

![Frontal View 1](screenshots/frontal_view_1.png)

### Frontal Input - Side View

![Frontal View 2](screenshots/frontal_view_2.png)

### Profile Input - Side View

![Profile View 1](screenshots/profile_view_1.png)

### Profile Input - Rear View

![Profile View 2](screenshots/profile_view_2.png)

## 9. Analysis of Results

When comparing the frontal reconstruction with my original photograph, I observed that the general facial structure was maintained. The positions of the eyes, nose, mouth and jaw were reasonably represented. However, the mouth in the reconstructed model appeared slightly more open than in the original photograph.

The reconstruction from the profile image represented the side shape of my face, particularly the nose and chin. However, since only one side of the face was visible in the photograph, the appearance of the remaining regions depended on the model's predictions.

I also noticed that both reconstructed models appeared smoother than my original photographs. Details such as facial hair were not properly represented in the geometry. This could have influenced the reconstruction around the chin and jawline.

The frontal photograph provided more visible facial landmarks compared with the profile photograph. In the profile reconstruction, several landmarks were not visible due to the viewing angle.

The rear view of the profile reconstruction also shows that DECA estimated parts of the head that were not directly visible in the original photograph.

Overall, both reconstructions were visually reasonable, although there were noticeable differences between the original photographs and the generated geometry.

## 10. Limitations and Possible Validation

One of the main limitations of this method is that a single 2D photograph does not provide complete information about the depth and geometry of the face.

For example, the opposite side of the face and the back of the head are not fully visible in a profile photograph. Therefore, the model has to estimate these regions based on the information learned during training.

Although the reconstructed models appear visually reasonable, this does not necessarily mean that their physical measurements are accurate.

I did not calculate geometric accuracy in millimetres because an independent 3D reference was not available.

One possible way to evaluate the reconstruction would be to take an additional photograph from a 45-degree angle and compare its facial features with a rendered view of the reconstructed model from the same angle.

This could help identify differences in the facial contour, nose, cheeks and chin, although it would still not provide a complete measurement of geometric accuracy.

## 11. Conclusion

In this assignment, I successfully reconstructed 3D facial models from both frontal and profile photographs using DECA.

The experiment helped me understand the practical steps involved in using an existing computer vision research implementation, from configuring the environment and resolving dependency issues to generating and visualising 3D models.

I also understood that reconstructing a face from a single image has certain limitations, particularly when some facial regions are not visible in the original photograph.

The quality of a reconstruction should therefore not be evaluated only by its visual appearance, but also by considering the available input information and the assumptions made by the model.

## 12. References and AI Assistance

1. Feng et al. (2021). Learning an Animatable Detailed 3D Face Model from In-The-Wild Images. SIGGRAPH 2021.
   https://arxiv.org/abs/2012.04012

2. DECA official implementation.
   https://github.com/yfeng95/DECA

3. FLAME facial model.
   https://flame.is.tue.mpg.de/

4. DECA compatibility discussion.
   https://github.com/yfeng95/DECA/pull/235

5. ChatGPT (OpenAI) was used as a supporting tool for understanding the installation process, resolving compatibility issues, preparing execution and visualisation commands, and organising the documentation. I captured the original photographs, executed the implementation in Google Colab and obtained the reconstruction results for this assignment.
