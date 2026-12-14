# Image Segmentation Using Advanced Edge Detection

An interactive desktop application for grayscale image processing and
edge detection, developed in Python.

The application lets users load a grayscale image, simulate noise,
reduce noise, optionally improve image contrast using manual histogram
equalization, and compare two edge-detection methods: **Canny** and
**Difference of Gaussians (DoG)**.

## Features

-   Load grayscale images from your computer (`.png`, `.jpg`, `.jpeg`,
    `.bmp`, `.tif`, and `.tiff`).
-   Add **Gaussian** or **Salt & Pepper** noise.
-   Apply **Gaussian Blur** or **Median Blur** for denoising.
-   Enable or disable manual **Histogram Equalization**.
-   Run the project's manual implementation of **Canny Edge Detection**.
-   Run **Difference of Gaussians (DoG)** edge detection.
-   Adjust Canny thresholds and DoG sigma/threshold parameters.
-   View the original, preprocessed, Canny, and DoG images side by side.
-   Compare the number and percentage of detected edge pixels in a
    results table.

## Technologies and Libraries

  -----------------------------------------------------------------------
  Technology / Library                Purpose
  ----------------------------------- -----------------------------------
  Python                              Main programming language

  Tkinter (`tkinter`, `ttk`,          Desktop graphical user interface
  `filedialog`, `messagebox`)         

  OpenCV (`cv2`)                      Image loading, Gaussian and Median
                                      filtering, Sobel operations,
                                      normalization, and thresholding

  NumPy (`numpy`)                     Image arrays and numerical
                                      operations

  Pillow (`PIL`)                      Converting and displaying images in
                                      the GUI

  `pathlib`                           Handling file paths and filenames
  -----------------------------------------------------------------------

`tkinter` and `pathlib` are part of Python's standard library in typical
Python installations. The packages listed in `requirements.txt` are
installed with pip.

## Algorithms and Processing Pipeline

### 1. Noise Addition

The application can add either: - **Gaussian noise:** random values
sampled from a normal distribution are added to image pixels. - **Salt &
Pepper noise:** randomly selected pixels are changed to black or white.

### 2. Noise Removal

The available denoising options are: - **Gaussian Blur:** applies a
Gaussian filter with a 5×5 kernel and sigma 1.0. - **Median Blur:**
applies a median filter with kernel size 5. - **None:** leaves the noisy
image unchanged.

### 3. Manual Histogram Equalization

When enabled, the application calculates the image histogram and
cumulative distribution function (CDF), then builds a lookup table (LUT)
to redistribute intensity values and improve contrast.

### 4. Canny Edge Detection

The project implements the following Canny stages: 1. Gaussian
smoothing. 2. Gradient calculation using Sobel operators. 3. Gradient
magnitude and direction calculation. 4. Non-Maximum Suppression (NMS).
5. Double thresholding. 6. Hysteresis-based edge tracking.

### 5. Difference of Gaussians (DoG)

The DoG function: 1. Blurs the image using two different sigma values.
2. Calculates the absolute difference between the blurred images. 3.
Normalizes the difference image to the range 0--255. 4. Applies binary
thresholding to produce the edge result.

### 6. Comparison

For each method, the application displays: - Edge pixel count. - Edge
pixel percentage. - Parameters used. - A short observation about the
detected result.

The edge percentage is calculated as:

`(number of edge pixels / total number of pixels) × 100`

## Project Structure

The repository is organized as follows:

``` text
Image-Segmentation-Using-Advanced-Edge-Detection/
├── image_segmentation.py
├── requirements.txt
├── README.md
├── project_output.png
└── Project_Report.pdf
```

The `screenshots/` and `report/` folders are optional. Add them to the
repository only if you include those files. If your filenames or folder
names differ, update this section accordingly.

## Installation

### Prerequisites

-   Python installed on your computer.
-   pip, which is normally included with Python.

### 1. Clone the repository

Replace `Alaahassab` with the GitHub account name that owns the
repository:

``` bash
git clone https://github.com/Alaahassab/Image-Segmentation-Using-Advanced-Edge-Detection.git
```

### 2. Open the project folder

``` bash
cd Image-Segmentation-Using-Advanced-Edge-Detection
```

### 3. (Recommended) Create and activate a virtual environment

**Windows:**

``` bash
python -m venv .venv
.venv\Scripts\activate
```

**macOS / Linux:**

``` bash
python3 -m venv .venv
source .venv/bin/activate
```

### 4. Install the required packages

``` bash
python -m pip install -r requirements.txt
```

## How to Run

From the project folder, run:

**Windows:**

``` bash
python image_segmentation.py
```

**macOS / Linux:**

``` bash
python3 image_segmentation.py
```

The application window should open.

## How to Use the Application

1.  Click **Open Image** and select an image file.
2.  Choose a noise type: `None`, `Gaussian`, or `Salt & Pepper`.
3.  Set the noise level.
4.  Choose a denoising option: `None`, `Gaussian`, or `Median`.
5.  Enable or disable **Hist. Equalization**.
6.  Set the Canny **Low** and **High** thresholds.
7.  Set DoG **Sigma1**, **Sigma2**, and **Threshold**.
8.  Click **Run** to process the image.
9.  Review the four image panels and the comparison table.

The Canny thresholds must satisfy `0 <= Low < High <= 255`. The DoG
threshold must be between 0 and 255. The two DoG sigma values must be
positive and different.

## Screenshots

Add screenshots of the running application to the `screenshots/` folder.
For example, if the file is named `project_output.png`, it can be

![Project output](output.png)

If you do not add this screenshot, remove the image line above or
replace it with the actual screenshot filename.

## Dataset

No external public dataset was used. The application loads supported
image files directly from the user's computer. The project report
describes testing with a sample grayscale texture image of size 684 ×
1000 pixels.

## Team Members

-   آية حسن علي إبراهيم
-   آية حامد عبد القادر أبو كيلة
-   آية علي أحمد فضل
-   رحمة أيمن سمير خير الله
-   رحمة كريم البالسي
-   آلاء حسن إبراهيم سالم
-   حنين عصام أحمد جادو
-   منة الله علي مهدي أحمد
-   منه محمد محمود حمص
-   رودينة أحمد عبدالعال

## Course Information

-   **Course:** Digital Image Processing
-   **Department:** Computer Science
-   **Faculty:** Faculty of Computers and Informatics
-   **University:** Suez Canal University

## Notes

-   This is an educational image-processing project.
-   Canny is implemented in the project code rather than called as
    OpenCV's built-in Canny function.
-   The DoG edge-detection steps are implemented in the project code
    using OpenCV's Gaussian filtering and thresholding operations.
