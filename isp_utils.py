import sys
import cv2
import numpy as np
import tensorflow as tf
import os

# --- CONFIG ---
MODEL_PATH = 'mycoscan_model.h5'
IMG_SIZE = (224, 224)
CLASS_NAMES = ['fungal', 'healthy'] 

# Load Model
if not os.path.exists(MODEL_PATH):
    print("Error: Model file not found.")
    sys.exit()

try:
    model = tf.keras.models.load_model(MODEL_PATH)
except Exception as e:
    print(f"Error loading model: {e}")
    sys.exit()

# --- HELPER: ADD BORDER ---
def draw_border(img, color=(255, 255, 255), thickness=10):
    """Adds a colored border around an image."""
    # Create new image with border size
    h, w = img.shape[:2]
    bordered_img = np.zeros((h + 2*thickness, w + 2*thickness, 3), dtype=np.uint8)
    # Fill with border color
    bordered_img[:] = color
    # Place original image in the center
    bordered_img[thickness:h+thickness, thickness:w+thickness] = img
    return bordered_img

# --- 1. PREPROCESSING ---
def get_isp_stages(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lower_green = np.array([25, 20, 20])
    upper_green = np.array([100, 255, 255])
    mask = cv2.inRange(hsv, lower_green, upper_green)
    
    kernel = np.ones((5,5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    segmented = cv2.bitwise_and(img, img, mask=mask)
    return segmented, mask

# --- 2. GRAD-CAM ---
def get_gradcam(img_array, model):
    layer_name = ''
    for layer in reversed(model.layers):
        if 'Conv' in layer.name or 'relu' in layer.name:
            if len(layer.output_shape) == 4:
                layer_name = layer.name
                break
    
    grad_model = tf.keras.models.Model(
        [model.inputs], [model.get_layer(layer_name).output, model.output]
    )

    with tf.GradientTape() as tape:
        last_conv_layer_output, preds = grad_model(img_array)
        pred_index = tf.argmax(preds[0])
        class_channel = preds[:, pred_index]

    grads = tape.gradient(class_channel, last_conv_layer_output)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    last_conv_layer_output = last_conv_layer_output[0]
    heatmap = last_conv_layer_output @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
    return heatmap.numpy()

# --- 3. SEVERITY ---
def calculate_severity(img, heatmap, leaf_mask):
    total_leaf_pixels = cv2.countNonZero(leaf_mask)
    if total_leaf_pixels == 0: return 0, "Unknown", np.zeros_like(leaf_mask)

    heatmap_resized = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
    _, infection_mask = cv2.threshold(heatmap_resized, 0.60, 1.0, cv2.THRESH_BINARY)
    infection_mask = np.uint8(infection_mask * 255)
    
    infection_on_leaf = cv2.bitwise_and(infection_mask, leaf_mask)
    infected_pixels = cv2.countNonZero(infection_on_leaf)

    ratio = (infected_pixels / total_leaf_pixels) * 100

    if ratio < 5: label = "STAGE 1 (Early)"
    elif ratio < 15: label = "STAGE 2 (Moderate)"
    elif ratio < 30: label = "STAGE 3 (Severe)"
    else: label = "STAGE 4 (CRITICAL)"
    
    return ratio, label, infection_on_leaf

def analyze(img_path):
    print(f"Analyzing: {img_path}...")
    original = cv2.imread(img_path)
    if original is None:
        print("Error: Could not read image.")
        return

    DISPLAY_SIZE = (300, 300)
    BORDER_THICKNESS = 5
    
    # 1. ISP Pipeline
    segmented_img, leaf_mask = get_isp_stages(original)
    
    # Prepare for AI
    img_resized = cv2.resize(original, IMG_SIZE)
    img_array = np.expand_dims(img_resized, axis=0)
    img_array = tf.keras.applications.mobilenet_v2.preprocess_input(img_array)

    # 2. Prediction
    preds = model.predict(img_array)
    label = CLASS_NAMES[np.argmax(preds)]
    
    # --- BUILD DASHBOARD TILES ---
    t1 = cv2.resize(original, DISPLAY_SIZE)
    cv2.putText(t1, "1. RAW", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    t1 = draw_border(t1, color=(100, 100, 100), thickness=BORDER_THICKNESS) # Grey border

    leaf_mask_vis = cv2.cvtColor(leaf_mask, cv2.COLOR_GRAY2BGR)
    t2 = cv2.resize(leaf_mask_vis, DISPLAY_SIZE)
    cv2.putText(t2, "2. LEAF MASK", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    t2 = draw_border(t2, color=(0, 255, 0), thickness=BORDER_THICKNESS) # Green border

    t3 = cv2.resize(segmented_img, DISPLAY_SIZE)
    cv2.putText(t3, "3. ISP CLEAN", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    t3 = draw_border(t3, color=(100, 100, 100), thickness=BORDER_THICKNESS) # Grey border

    if label == 'fungal':
        heatmap = get_gradcam(img_array, model)
        sev_pct, sev_lbl, inf_mask = calculate_severity(original, heatmap, leaf_mask)
        
        hm_resized = cv2.resize(heatmap, DISPLAY_SIZE)
        hm_uint8 = np.uint8(255 * hm_resized)
        t4 = cv2.applyColorMap(hm_uint8, cv2.COLORMAP_JET)
        cv2.putText(t4, "4. AI ATTENTION", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        t4 = draw_border(t4, color=(0, 0, 255), thickness=BORDER_THICKNESS) # Red border

        inf_mask_vis = cv2.cvtColor(inf_mask, cv2.COLOR_GRAY2BGR)
        t5 = cv2.resize(inf_mask_vis, DISPLAY_SIZE)
        cv2.putText(t5, "5. INFECT MASK", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        t5 = draw_border(t5, color=(0, 0, 255), thickness=BORDER_THICKNESS) # Red border
        
        hm_full = cv2.resize(heatmap, (original.shape[1], original.shape[0]))
        hm_full = np.uint8(255 * hm_full)
        hm_colored = cv2.applyColorMap(hm_full, cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(original, 0.6, hm_colored, 0.4, 0)
        t6 = cv2.resize(overlay, DISPLAY_SIZE)
        cv2.putText(t6, f"{sev_lbl}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
        cv2.putText(t6, f"Sev: {sev_pct:.1f}%", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
        t6 = draw_border(t6, color=(0, 0, 255), thickness=BORDER_THICKNESS) # Red border

    else:
        blank = np.zeros((DISPLAY_SIZE[1] + 2*BORDER_THICKNESS, DISPLAY_SIZE[0] + 2*BORDER_THICKNESS, 3), dtype=np.uint8)
        t4 = blank.copy(); cv2.putText(t4, "NO HEATMAP", (50, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
        t5 = blank.copy(); cv2.putText(t5, "NO INFECTION", (50, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
        
        t6_base = cv2.resize(original, DISPLAY_SIZE)
        cv2.putText(t6_base, "HEALTHY", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        t6 = draw_border(t6_base, color=(0, 255, 0), thickness=BORDER_THICKNESS) # Green border

    # --- STITCH GRID ---
    row1 = np.hstack((t1, t2, t3))
    row2 = np.hstack((t4, t5, t6))
    dashboard = np.vstack((row1, row2))

    # Add a final outer black border to the whole dashboard for cleanliness
    dashboard = draw_border(dashboard, color=(0,0,0), thickness=5)

    print("-" * 30)
    print(f"Diagnosis: {label.upper()}")
    if label == 'fungal':
        print(f"Severity: {sev_pct:.2f}% ({sev_lbl})")
    print("Opening Dashboard...")
    
    cv2.imshow("MycoScanX: 6-Stage Analysis", dashboard)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    if len(sys.argv) > 1:
        analyze(sys.argv[1])
    else:
        print("Usage: python mycoscan_cli.py <path_to_image>")