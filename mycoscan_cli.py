import sys
import cv2
import numpy as np
import tensorflow as tf
import os

# --- CONFIG ---
MODEL_PATH = 'mycoscan_model.h5'
IMG_SIZE = (224, 224)
CLASS_NAMES = ['fungal', 'healthy'] 

if not os.path.exists(MODEL_PATH):
    print("Error: Model file not found.")
    sys.exit()

try:
    model = tf.keras.models.load_model(MODEL_PATH)
except Exception as e:
    print(f"Error loading model: {e}")
    sys.exit()

# --- HELPER: BORDER ---
def draw_border(img, color=(255, 255, 255), thickness=10):
    h, w = img.shape[:2]
    bordered = np.zeros((h + 2*thickness, w + 2*thickness, 3), dtype=np.uint8)
    bordered[:] = color
    bordered[thickness:h+thickness, thickness:w+thickness] = img
    return bordered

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
    grad_model = tf.keras.models.Model([model.inputs], [model.get_layer(layer_name).output, model.output])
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

# --- 3. SEVERITY (TUNED FOR INDIVIDUAL SPOTS) ---
def calculate_severity(img, heatmap, leaf_mask):
    total_leaf_pixels = cv2.countNonZero(leaf_mask)
    if total_leaf_pixels == 0: return 0, "Unknown", np.zeros_like(leaf_mask)

    heatmap_resized = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
    
    # --- TUNING HERE: INCREASED THRESHOLD TO 0.75 ---
    # This ignores the "faint" heat around the edges and only picks the 
    # intense centers, effectively separating the spots.
    _, infection_mask = cv2.threshold(heatmap_resized, 0.75, 1.0, cv2.THRESH_BINARY)
    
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
    
    # ISP & AI Prep
    segmented_img, leaf_mask = get_isp_stages(original)
    img_resized = cv2.resize(original, IMG_SIZE)
    img_array = np.expand_dims(img_resized, axis=0)
    img_array = tf.keras.applications.mobilenet_v2.preprocess_input(img_array)

    # Predict
    preds = model.predict(img_array)
    label = CLASS_NAMES[np.argmax(preds)]
    
    # --- TILES ---
    t1 = draw_border(cv2.resize(original, DISPLAY_SIZE), (100,100,100), BORDER_THICKNESS)
    cv2.putText(t1, "1. RAW", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

    t2 = draw_border(cv2.resize(cv2.cvtColor(leaf_mask, cv2.COLOR_GRAY2BGR), DISPLAY_SIZE), (0,255,0), BORDER_THICKNESS)
    cv2.putText(t2, "2. LEAF MASK", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

    t3 = draw_border(cv2.resize(segmented_img, DISPLAY_SIZE), (100,100,100), BORDER_THICKNESS)
    cv2.putText(t3, "3. ISP CLEAN", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

    if label == 'fungal':
        heatmap = get_gradcam(img_array, model)
        sev_pct, sev_lbl, inf_mask = calculate_severity(original, heatmap, leaf_mask)
        
        # Tile 4: AI Heatmap
        hm_resized = cv2.resize(heatmap, DISPLAY_SIZE)
        t4 = draw_border(cv2.applyColorMap(np.uint8(255 * hm_resized), cv2.COLORMAP_JET), (0,0,255), BORDER_THICKNESS)
        cv2.putText(t4, "4. AI ATTENTION", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

        # Tile 5: Infection Mask (High Precision)
        t5 = draw_border(cv2.resize(cv2.cvtColor(inf_mask, cv2.COLOR_GRAY2BGR), DISPLAY_SIZE), (0,0,255), BORDER_THICKNESS)
        cv2.putText(t5, "5. SPOT ISOLATION", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)
        
        # Tile 6: Final Overlay
        hm_full = cv2.resize(heatmap, (original.shape[1], original.shape[0]))
        hm_colored = cv2.applyColorMap(np.uint8(255 * hm_full), cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(original, 0.6, hm_colored, 0.4, 0)
        
        # --- DRAW INDIVIDUAL BORDERS ---
        # Finding contours on the High Precision mask breaks the blob into spots
        contours, _ = cv2.findContours(inf_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, (0, 0, 0), 2) # Black borders around EACH spot
        
        t6 = draw_border(cv2.resize(overlay, DISPLAY_SIZE), (0,0,255), BORDER_THICKNESS)
        cv2.putText(t6, f"{sev_lbl}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,255), 2)
        cv2.putText(t6, f"Sev: {sev_pct:.1f}%", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,255), 2)

    else:
        blank = np.zeros((DISPLAY_SIZE[1]+2*BORDER_THICKNESS, DISPLAY_SIZE[0]+2*BORDER_THICKNESS, 3), np.uint8)
        t4=blank.copy(); cv2.putText(t4, "NO HEATMAP", (50,150), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
        t5=blank.copy(); cv2.putText(t5, "NO INFECTION", (50,150), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
        t6 = draw_border(cv2.resize(original, DISPLAY_SIZE), (0,255,0), BORDER_THICKNESS)
        cv2.putText(t6, "HEALTHY", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    # Stitch
    row1 = np.hstack((t1, t2, t3))
    row2 = np.hstack((t4, t5, t6))
    dashboard = np.vstack((row1, row2))
    dashboard = draw_border(dashboard, (0,0,0), 5)

    print("-" * 30)
    print(f"Diagnosis: {label.upper()}")
    if label == 'fungal': print(f"Severity: {sev_pct:.2f}% ({sev_lbl})")
    print("Opening Dashboard...")
    cv2.imshow("MycoScanX: 6-Stage Analysis", dashboard)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    if len(sys.argv) > 1:
        analyze(sys.argv[1])
    else:
        print("Usage: python mycoscan_cli.py <path_to_image>")