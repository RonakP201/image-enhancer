# Modern Image Color Manipulation and Background Blur Editor

## Course
CSIT 574 – Image Processing

## Student
Ronak Prajapati

## Description
This project demonstrates a desktop image enhancement tool implemented with Python.
It describes basic image processing methods: exposure adjustment, 
contrast modulation, and manipulation of hue and saturation, as well as tone curves and filters.
Moreover, background blurring techniques, based on classic 
radial blurs and an AI segmentation method (rembg), have also been integrated.

The aim of this project is to provide a clear and educational platform that will allow 
individuals to analyze and understand image processing operations.

## Features
- Exposure and contrast adjustment  
- Highlights, shadows, whites, and blacks control  
- Hue, saturation, vibrance, temperature, and tint adjustment  
- Tone curve (gamma-based)  
- Filters: Grayscale, Sepia, Negative, Sharpen, Cartoon  
- Presets: Warm, Cool, Vintage, High Contrast  
- Image rotation and flipping  
- Background blur (radial and AI-based)  
- Side-by-side original and processed image preview  

## Files Included
- `img_enh.py` – Main Python application  
- `Photo.jpg` – Sample input image used for testing  

## Requirements
- Python 3.x  
- OpenCV (`opencv-python`)  
- NumPy  
- Pillow  
- customtkinter  
- tkinter (included with Python)  
- rembg  
- onnxruntime 

## How to Run
1. Install required libraries:
   ```bash
      pip install opencv-python numpy pillow customtkinter rembg onnxruntime