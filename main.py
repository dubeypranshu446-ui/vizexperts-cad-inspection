import json
import cv2
import numpy as np

# 1. Load files
real_img = cv2.imread("BG_00.png")
cad_img = cv2.imread("FG_00.png")
mask_img = cv2.imread("Mask_00_00.bmp")

if real_img is None or cad_img is None or mask_img is None:
    raise FileNotFoundError("Check that BG_00.png, FG_00.png, and Mask_00_00.bmp are in the folder.")

with open("0000.json", "r") as f:
    data = json.load(f)

parts_list = list(data.values())[0]

# Standardize resolution for consistent edge detection
orig_h, orig_w = real_img.shape[:2]
work_w = 1000
scale = work_w / float(orig_w)
work_h = int(orig_h * scale)

real_small = cv2.resize(real_img, (work_w, work_h), interpolation=cv2.INTER_AREA)
cad_small = cv2.resize(cad_img, (work_w, work_h), interpolation=cv2.INTER_AREA)
# Use INTER_NEAREST for the mask so stencil IDs don't get blurred!
mask_small = cv2.resize(mask_img[:, :, 2], (work_w, work_h), interpolation=cv2.INTER_NEAREST)

# Compute edges on standardized images
real_gray = cv2.cvtColor(real_small, cv2.COLOR_BGR2GRAY)
cad_gray = cv2.cvtColor(cad_small, cv2.COLOR_BGR2GRAY)

real_edges = cv2.Canny(cv2.GaussianBlur(real_gray, (5, 5), 0), 30, 100)
cad_edges = cv2.Canny(cv2.GaussianBlur(cad_gray, (5, 5), 0), 30, 100)

# Dilate real edges slightly to allow minor 2-3px alignment differences
tolerance_kernel = np.ones((7, 7), np.uint8)
real_edges_dilated = cv2.dilate(real_edges, tolerance_kernel, iterations=1)

# Full-res copies for clean, high-res visualization
real_vis = real_img.copy()
cad_vis = cad_img.copy()
overlay_real = real_img.copy()
overlay_cad = cad_img.copy()

# Scale drawing thickness for 4K images
line_thickness = max(3, int(orig_w / 450))
font_scale = max(0.8, orig_w / 2200.0)
font_thickness = max(2, int(orig_w / 1200))

results = []
boundary_kernel = np.ones((5, 5), np.uint8)

# 2. Evaluate each part
for part in parts_list:
    name = part["Name"]
    stencil_val = part["StencilValue"]

    part_mask_small = np.where(mask_small == stencil_val, 255, 0).astype(np.uint8)
    pixel_count = cv2.countNonZero(part_mask_small)

    # Skip parts not visible in this view
    if pixel_count < 40:
        continue

    # Dilate mask slightly to include the part's outer edges
    part_roi = cv2.dilate(part_mask_small, boundary_kernel, iterations=1)

    # CAD edges belonging to this part
    part_cad_edges = cv2.bitwise_and(cad_edges, cad_edges, mask=part_roi)
    total_cad_edges = cv2.countNonZero(part_cad_edges)

    if total_cad_edges == 0:
        continue

    # How many of those CAD edges are confirmed in the Real image?
    matched_edges = cv2.bitwise_and(part_cad_edges, real_edges_dilated)
    edge_recall = cv2.countNonZero(matched_edges) / float(total_cad_edges)

    # Threshold: Present parts typically match > 45% of their CAD edges
    THRESHOLD = 0.45
    is_present = edge_recall >= THRESHOLD

    status = "PRESENT" if is_present else "ABSENT"
    results.append((name, stencil_val, round(edge_recall, 4), status))

    # 3. Highlight on full-resolution images (Green = Present, Red = Absent)
    color = (0, 255, 0) if is_present else (0, 0, 255)
    full_mask = np.where(mask_img[:, :, 2] == stencil_val, 255, 0).astype(np.uint8)

    # Semi-transparent fill
    overlay_real[full_mask == 255] = color
    overlay_cad[full_mask == 255] = color

    # Crisp outer contour
    contours, _ = cv2.findContours(full_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(real_vis, contours, -1, color, line_thickness)
    cv2.drawContours(cad_vis, contours, -1, color, line_thickness)

# Blend semi-transparent highlights (25% opacity)
real_vis = cv2.addWeighted(overlay_real, 0.25, real_vis, 0.75, 0)
cad_vis = cv2.addWeighted(overlay_cad, 0.25, cad_vis, 0.75, 0)

# Print summary table
print(f"{'Part Name':<38} | {'Stencil':<7} | {'Recall':<8} | {'Status'}")
print("-" * 70)
for r in results:
    print(f"{r[0]:<38} | {r[1]:<7} | {r[2]:<8} | {r[3]}")

# Save outputs
cv2.imwrite("output_real_highlighted.png", real_vis)
cv2.imwrite("output_cad_highlighted.png", cad_vis)
print("\nSaved output_real_highlighted.png and output_cad_highlighted.png")