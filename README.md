# Sign Language Embedding Toolkit

This toolkit provides scripts and utilities for extracting, normalizing, and learning embeddings from sign language video datasets using pose estimation.

## Project Structure
- `step1_load_class_map.py` to `step7_infer_unseen_video.py`: Stepwise scripts for processing and learning from sign language videos.
- `dataset/`: (Not included) Contains raw datasets and metadata.
- `extracted_pose/`, `extracted_pose_full/`, `normalized_pose/`, etc.: (Not included) Output folders for processed data.

## Dataset Download Instructions
The datasets and extracted pose folders are not included in this repository due to their large size.

**To use this toolkit:**
1. Download the required datasets from your preferred source (e.g., [WLASL dataset](https://dxli94.github.io/WLASL/)).
2. Place the downloaded data in the corresponding folders (e.g., `dataset/`, `extracted_pose/`).
3. Update any paths in the scripts if your folder structure differs.

## Getting Started
1. Clone this repository:
   ```sh
   git clone https://github.com/your-username/sign-language-embedding-toolkit.git
   cd sign-language-embedding-toolkit
   ```
2. Install dependencies (if any):
   ```sh
   pip install -r requirements.txt
   ```
3. Follow the stepwise scripts to process your data.

## Notes
- Large folders are excluded via `.gitignore`.
- Please cite the original dataset sources if you use this toolkit in your research.

---
Feel free to update this README with more details about your workflow and requirements.
