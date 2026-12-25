<p align="center"><img src="assets/banner.svg" width="100%" alt="Lane Detection with Computer Vision: Finding lane lines with Canny edges and the Hough transform"></p>

> *A learning project from 2018, kept for reference and no longer maintained. The work continues in [Advanced lane finding](https://github.com/sharathsrini/Advance-Lane-Detection).*

<p align="center"><a href="https://github.com/sharathsrini/Lane-Detection-Using-Computer-Vision/actions/workflows/run.yml"><img src="https://github.com/sharathsrini/Lane-Detection-Using-Computer-Vision/actions/workflows/run.yml/badge.svg" alt="Find the lanes"></a></p>

The first step every self-driving car course takes: find the lane lines in a dashcam image using nothing but classic image processing. It is short, visual, and a good place to start if you are new to OpenCV.

### How it works

```mermaid
flowchart LR
    I["Road image"] --> G["Grayscale"] --> B["Gaussian blur"] --> C["Canny edges"]
    C --> M["Keep only the<br/>road ahead<br/>(trapezoid mask)"]
    M --> H["Hough transform<br/>line segments"]
    H --> A["Split by slope<br/>left / right<br/>average + extrapolate"]
    A --> O(["Two lane lines<br/>drawn on the image"])
```

### Results

<table>
<tr><td width="50%" align="center"><img src="output_29_0.png" width="100%" alt="Solid white lane on a curve"><br><sub>Solid white lane on a curve</sub></td><td width="50%" align="center"><img src="output_29_3.png" width="100%" alt="Solid yellow lane"><br><sub>Solid yellow lane</sub></td></tr>
<tr><td width="50%" align="center"><img src="output_29_4.png" width="100%" alt="Yellow and white lanes"><br><sub>Yellow and white lanes</sub></td><td width="50%" align="center"><img src="output_29_5.png" width="100%" alt="Car switching lanes"><br><sub>Car switching lanes</sub></td></tr>
</table>

Test images are in [`test_images/`](test_images) and clips in [`test_videos/`](test_videos). The write-up, including where it fails (curves, shadows, worn paint), is in [`Finding Lane Lines on the Road.pdf`](Finding%20Lane%20Lines%20on%20the%20Road.pdf).

### Rerun on every push

GitHub Actions loads the pipeline functions straight from the notebook with [`ci/run.py`](ci/run.py), runs them on every image in [`test_images/`](test_images), and checks every frame of the two test videos for a left and a right line.

<table>
<tr><td width="100%" align="center"><img src="results/test_images.png" width="100%" alt="Lane lines found on the six test images"><br><sub>Latest run on the six test images</sub></td></tr>
</table>

The run fails if any image or more than 5% of video frames lose a line. Latest numbers: [`results/summary.md`](results/summary.md).

### Run it

```bash
git clone https://github.com/sharathsrini/Lane-Detection-Using-Computer-Vision.git
cd Lane-Detection-Using-Computer-Vision
pip install opencv-python numpy matplotlib moviepy jupyter
jupyter notebook "Finding Lane Lines- CARND-Term-1- Submission.ipynb"
```

Next step: [Advanced Lane Finding](https://github.com/sharathsrini/Advance-Lane-Detection) handles curves with a bird's-eye warp and polynomial fits.

### Credits

The first project of Udacity's Self-Driving Car Engineer Nanodegree. The brief, the test images and videos and some helper functions in the notebook are Udacity's.

---

<sub>By <a href="https://github.com/sharathsrini">Sharath Srinivasan</a> · more work at <a href="https://sharathsrini.github.io">sharathsrini.github.io</a></sub>
