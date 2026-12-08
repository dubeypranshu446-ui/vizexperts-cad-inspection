# CAD vs. Real Part Presence Inspection

Automated computer vision pipeline to verify whether parts defined in a CAD assembly and JSON stencil map are present or absent in a real-world photograph.

## Problem Statement 1: Part Presence Detection

### Approach
1. **Stencil Mask Parsing:** Reads `0000.json` to map each part name to its corresponding pixel value in the lossless `Mask_00_00.bmp` Red channel.
2. **Resolution Standardization:** Downscales working images to 1000px width (`INTER_NEAREST` for masks to preserve exact stencil IDs) so edge thresholds remain consistent across 4K inputs.
3. **CAD-to-Real Edge Recall:** Computes Canny edges on both the CAD (`FG_00.png`) and Real (`BG_00.png`) images, dilates real edges slightly for minor alignment tolerance, and calculates the percentage of each part's CAD edges confirmed in the real image.
4. **Visual Highlighting:** Overlays **Green** contours/fills for `PRESENT` parts and **Red** contours/fills for `ABSENT` parts on both images.

### Output Results
| CAD Image Highlighted | Real Image Inspection |
| :---: | :---: |
| ![CAD Highlighted](output_cad_highlighted.png) | ![Real Highlighted](output_real_highlighted.png) |

### How to Run
```bash
pip install -r requirements.txt
python main.py