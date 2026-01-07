# Fungal Detection System (MycoScan)

This project is a deep learning-based solution designed to detect and classify fungal growth from image data. It includes scripts for model training, image preprocessing utilities, and a command-line interface for running predictions.

## 📁 Project Structure

* `mycoscan_cli.py`: Command-line interface to run detection on new images.
* `train_mycoscan.py`: The main script for training the deep learning model.
* `isp_utils.py`: Image Signal Processing utilities for data cleaning and augmentation.
* `check_paths.py`: A utility script to verify directory structures and data paths.
* `requirements.txt`: List of Python dependencies required to run the project.

---

## 🛠️ Installation & Setup

1.  **Clone the Repository:**
    ```bash
    git clone [https://github.com/dev-patel-nitk/fungal_detection.git](https://github.com/dev-patel-nitk/fungal_detection.git)
    cd fungal_detection
    ```

2.  **Set up a Virtual Environment (Recommended):**
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows use: venv\Scripts\activate
    ```

3.  **Install Dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

---

## 📊 Dataset & Model Files

**Important Note:** To keep the repository lightweight, the following items are excluded via `.gitignore`:
* `dataset/` (Contains train, test, and validation images)
* `mycoscan_model.h5` (The trained model weights)
* `venv/` (Local virtual environment)

### Data Setup
To run the training script, ensure your directory is organized as follows:
```text
fungal-detection/
├── dataset/
│   ├── train/
│   ├── test/
│   └── val/
