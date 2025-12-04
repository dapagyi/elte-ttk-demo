import cv2
import numpy as np
import torch
from ultralytics import YOLO


# --- 1. CONFIGURATION & STYLING ---
# device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
device = 'cpu'
model = YOLO("yolo11n.pt") 
model.to(device)

# --- PALETTE (Cyberpunk HUD) ---
# Format: (B, G, R)
C_BG_DARK     = (15, 15, 20)      # Almost Black
C_BG_PANEL    = (30, 30, 35)      # Panel Background
C_ACCENT_CYAN = (0, 255, 255)     # Titles / Headers
C_ACCENT_LIME = (50, 255, 50)     # Success / High confidence
C_ACCENT_WARN = (0, 140, 255)     # Orange/Gold for focus
C_TEXT_WHITE  = (240, 240, 240)
C_TEXT_GRAY   = (150, 150, 150)
C_GRID        = (50, 50, 60)

FONT = cv2.FONT_HERSHEY_SIMPLEX

# Dimensions
# ADJUST THESE VALUES TO FIT YOUR SCREEN RESOLUTION AND PREFERENCES
H_SCREEN = int(720*0.75)
W_COL_SIDE = int(480*0.75) #420
W_COL_MID  = int(260*0.75) #300 # Slightly wider for better text fit
SPACER_W   = int(10*0.75)

# --- 2. GRAPHICS ENGINE (The Polish) ---

def draw_ui_box(img, x, y, w, h, color=C_GRID, thickness=1):
    """Draws a 'Tech' bracket box (corners only)."""
    l = 15 # length of the corner lines
    # Top-Left
    cv2.line(img, (x, y), (x + l, y), color, thickness)
    cv2.line(img, (x, y), (x, y + l), color, thickness)
    # Top-Right
    cv2.line(img, (x + w, y), (x + w - l, y), color, thickness)
    cv2.line(img, (x + w, y), (x + w, y + l), color, thickness)
    # Bottom-Left
    cv2.line(img, (x, y + h), (x + l, y + h), color, thickness)
    cv2.line(img, (x, y + h), (x, y + h - l), color, thickness)
    # Bottom-Right
    cv2.line(img, (x + w, y + h), (x + w - l, y + h), color, thickness)
    cv2.line(img, (x + w, y + h), (x + w, y + h - l), color, thickness)

def draw_header(img, text, y, color=C_ACCENT_CYAN):
    """Draws a centered text with decorative lines."""
    text = text.upper()
    ts = cv2.getTextSize(text, FONT, 0.5, 1)[0]
    cx = img.shape[1] // 2
    
    # Text
    cv2.putText(img, text, (cx - ts[0]//2, y), FONT, 0.5, color, 1, cv2.LINE_AA)
    
    # Decorative lines
    line_gap = 10
    line_w = 40
    line_y = y - 5
    # Left Line
    cv2.line(img, (cx - ts[0]//2 - line_gap - line_w, line_y), (cx - ts[0]//2 - line_gap, line_y), C_GRID, 1)
    # Right Line
    cv2.line(img, (cx + ts[0]//2 + line_gap, line_y), (cx + ts[0]//2 + line_gap + line_w, line_y), C_GRID, 1)

def draw_tag(img, text, x, y, bg_color=C_ACCENT_CYAN, txt_color=(0,0,0)):
    """Draws a small filled rectangle with text (Tag style)."""
    ts = cv2.getTextSize(text, FONT, 0.35, 1)[0]
    pad = 4
    cv2.rectangle(img, (x, y - ts[1] - pad), (x + ts[0] + pad*2, y + pad), bg_color, -1)
    cv2.putText(img, text, (x + pad, y), FONT, 0.35, txt_color, 1, cv2.LINE_AA)

def apply_overlay_text(img, text, x, y, scale=0.4):
    """Adds a dark semi-transparent box behind text for readability."""
    ts = cv2.getTextSize(text, FONT, scale, 1)[0]
    pad = 4
    # ROI for background
    bg_rect = (x - pad, y - ts[1] - pad, ts[0] + pad*2, ts[1] + pad*2)
    
    # Safety check for image bounds
    if bg_rect[0] < 0 or bg_rect[1] < 0: return
    
    sub = img[bg_rect[1]:bg_rect[1]+bg_rect[3], bg_rect[0]:bg_rect[0]+bg_rect[2]]
    if sub.shape[0] == 0 or sub.shape[1] == 0: return
    
    # Darken
    white_rect = np.full_like(sub, (0,0,0))
    res = cv2.addWeighted(sub, 0.6, white_rect, 0.4, 1.0)
    img[bg_rect[1]:bg_rect[1]+bg_rect[3], bg_rect[0]:bg_rect[0]+bg_rect[2]] = res
    
    cv2.putText(img, text, (x, y), FONT, scale, C_TEXT_WHITE, 1, cv2.LINE_AA)

def crop_and_resize(img, target_w, target_h):
    h, w, _ = img.shape
    scale = max(target_w/w, target_h/h)
    new_w, new_h = int(w * scale), int(h * scale)
    resized = cv2.resize(img, (new_w, new_h))
    start_x = (new_w - target_w) // 2
    start_y = (new_h - target_h) // 2
    return resized[start_y:start_y+target_h, start_x:start_x+target_w]

# --- 3. MODEL HOOKS ---
activations = {}
def get_activation(name):
    def hook(model, input, output):
        if isinstance(output, tuple): output = output[0]
        activations[name] = output.detach()
    return hook

model_layers = list(model.model.model.children())
model.model.model[0].register_forward_hook(get_activation('layer_0'))     # Edge
model.model.model[9].register_forward_hook(get_activation('layer_mid'))   # Parts
model.model.model[len(model_layers)-4].register_forward_hook(get_activation('layer_deep')) # Whole

# --- 4. VISUALIZATION COMPONENTS ---

def viz_step_1_matrix(source_img, target_img, y_offset):
    draw_header(target_img, "1. INPUT SIGNAL", y_offset + 15)
    y_start = y_offset + 30
    viz_h = 90
    
    # Logic
    h_src, w_src, _ = source_img.shape
    cx, cy = w_src // 2, h_src // 2
    box_size = 20
    
    # Draw Focus Box on Source
    cv2.rectangle(source_img, (cx-box_size, cy-box_size), (cx+box_size, cy+box_size), C_ACCENT_WARN, 1)
    draw_tag(source_img, "SCAN", cx-box_size, cy-box_size-5, C_ACCENT_WARN, (0,0,0))
    
    # Create Matrix Visualization
    patch = source_img[cy-box_size:cy+box_size, cx-box_size:cx+box_size]
    patch_resized = cv2.resize(patch, (viz_h, viz_h), interpolation=cv2.INTER_NEAREST)
    
    matrix_img = np.full((viz_h, viz_h, 3), C_BG_PANEL, dtype=np.uint8)
    grid_dim = 6
    cell_s = viz_h // grid_dim
    
    small_gray = cv2.cvtColor(cv2.resize(patch, (grid_dim, grid_dim)), cv2.COLOR_BGR2GRAY)
    
    for r in range(grid_dim):
        for c in range(grid_dim):
            val = small_gray[r, c]
            # Color based on intensity
            color_intensity = int(val)
            text_color = (0, color_intensity, 0) # Matrix Green
            cv2.putText(matrix_img, str(val), (c*cell_s+2, (r+1)*cell_s-5), FONT, 0.3, text_color, 1)

    # Placement
    mid_x = target_img.shape[1] // 2
    
    # Left: Patch
    x_l = mid_x - viz_h - 15
    target_img[y_start:y_start+viz_h, x_l:x_l+viz_h] = patch_resized
    draw_ui_box(target_img, x_l, y_start, viz_h, viz_h, C_GRID)
    
    # Right: Matrix
    x_r = mid_x + 15
    target_img[y_start:y_start+viz_h, x_r:x_r+viz_h] = matrix_img
    draw_ui_box(target_img, x_r, y_start, viz_h, viz_h, C_GRID)
    
    # Arrow
    cv2.arrowedLine(target_img, (x_l+viz_h+2, y_start+viz_h//2), (x_r-2, y_start+viz_h//2), C_ACCENT_CYAN, 1, tipLength=0.2)
    
    return y_start + viz_h + 20

def viz_step_2_filters(tensor, target_img, y_offset):
    draw_header(target_img, "2. FEATURE EXTRACTION", y_offset + 15)
    if tensor is None: return y_offset + 150
    y_start = y_offset + 30
    
    viz_w = target_img.shape[1] - 60
    viz_h = viz_w # Square layout
    
    # Render 2x2 Grid
    filters = tensor[0, 0:4].cpu().float() # ADJUST THE SELECTED FILTERS HERE (second dimension of tensor)
    f_min, f_max = filters.min(), filters.max()
    filters = (filters - f_min) / (f_max - f_min + 1e-6)
    
    sub_w, sub_h = viz_w // 2, viz_h // 2
    x_base = (target_img.shape[1] - viz_w) // 2
    
    for i in range(4):
        r, c = i // 2, i % 2
        
        f_img = (filters[i].numpy() * 255).astype(np.uint8)
        f_color = cv2.applyColorMap(f_img, cv2.COLORMAP_VIRIDIS)
        f_resized = cv2.resize(f_color, (sub_w, sub_h), interpolation=cv2.INTER_NEAREST)
        
        px = x_base + c * sub_w
        py = y_start + r * sub_h
        
        # Draw Image
        target_img[py:py+sub_h, px:px+sub_w] = f_resized
        # Draw Border
        cv2.rectangle(target_img, (px, py), (px+sub_w, py+sub_h), C_BG_DARK, 1)
    
    # Frame the whole block
    draw_ui_box(target_img, x_base, y_start, viz_w, viz_h, C_ACCENT_CYAN)
    
    return y_start + viz_h + 20

def viz_step_3_heatmaps(t_mid, t_deep, target_img, y_offset):
    draw_header(target_img, "3. SEMANTIC DEPTH", y_offset + 15)
    if t_mid is None: return y_offset + 150
    y_start = y_offset + 30
    
    viz_w = target_img.shape[1] - 60
    viz_h = viz_w // 2
    box_w = viz_w // 2
    x_base = (target_img.shape[1] - viz_w) // 2
    
    def make_map(tensor):
        e = torch.norm(tensor, dim=1)[0].float()
        e = (e - e.min()) / (e.max() - e.min() + 1e-6)
        img = (e.cpu().numpy() * 255).astype(np.uint8)
        col = cv2.applyColorMap(img, cv2.COLORMAP_INFERNO)
        return cv2.resize(col, (box_w, viz_h), interpolation=cv2.INTER_NEAREST)

    # Draw Maps
    img_mid = make_map(t_mid)
    img_deep = make_map(t_deep)
    
    # Left
    target_img[y_start:y_start+viz_h, x_base:x_base+box_w] = img_mid
    apply_overlay_text(target_img, "LOW LVL", x_base + 10, y_start + viz_h - 10)
    
    # Right
    target_img[y_start:y_start+viz_h, x_base+box_w:x_base+viz_w] = img_deep
    apply_overlay_text(target_img, "HIGH LVL", x_base + box_w + 10, y_start + viz_h - 10)
    
    # Frame
    cv2.line(target_img, (x_base+box_w, y_start), (x_base+box_w, y_start+viz_h), C_BG_DARK, 2)
    draw_ui_box(target_img, x_base, y_start, viz_w, viz_h, C_ACCENT_WARN)
    
    return y_start + viz_h + 20

def viz_step_4_probs(results, target_img, y_offset):
    draw_header(target_img, "4. CLASSIFICATION", y_offset + 15)
    y_start = y_offset + 35
    viz_w = target_img.shape[1] - 40
    x_base = 20
    
    if len(results) > 0 and results[0].boxes:
        boxes = results[0].boxes
        if len(boxes.conf) > 0:
            indices = torch.argsort(boxes.conf, descending=True)[:3]
            
            for i, idx in enumerate(indices):
                conf = float(boxes.conf[idx])
                name = results[0].names[int(boxes.cls[idx])].upper()
                
                bar_y = y_start + i * 35
                
                # 1. Bar Background (Track)
                cv2.rectangle(target_img, (x_base, bar_y), (x_base + viz_w, bar_y + 15), C_BG_PANEL, -1)
                
                # 2. Bar Fill
                fill_w = int(viz_w * conf)
                cv2.rectangle(target_img, (x_base, bar_y), (x_base + fill_w, bar_y + 15), C_ACCENT_LIME, -1)
                
                # 3. Text Label (Above Bar)
                label_text = f"{name} // {int(conf*100)}%"
                cv2.putText(target_img, label_text, (x_base, bar_y - 5), FONT, 0.35, C_TEXT_WHITE, 1, cv2.LINE_AA)

# --- 5. MAIN LOOP ---
cap = cv2.VideoCapture(0)
cv2.namedWindow("Neural Vision", cv2.WINDOW_NORMAL)

while True:
    ret, frame = cap.read()
    if not ret: break
    
    # A. PRE-PROCESSING
    input_frame = crop_and_resize(frame, W_COL_SIDE, H_SCREEN)
    
    # B. INFERENCE
    results = model(input_frame, verbose=False, conf=0.45)
    annotated_frame = results[0].plot()
    
    # C. VISUALIZATION CANVAS
    # 1. Left Column
    col_left = input_frame.copy()
    
    # 2. Middle Column
    col_mid = np.full((H_SCREEN, W_COL_MID, 3), C_BG_DARK, dtype=np.uint8)
    # Background Grid Texture (Vertical Lines)
    for x in range(0, W_COL_MID, 20):
        cv2.line(col_mid, (x, 0), (x, H_SCREEN), (20, 20, 25), 1)
    
    curr_y = 10
    curr_y = viz_step_1_matrix(col_left, col_mid, curr_y)
    curr_y = viz_step_2_filters(activations.get('layer_0'), col_mid, curr_y)
    curr_y = viz_step_3_heatmaps(activations.get('layer_mid'), activations.get('layer_deep'), col_mid, curr_y)
    viz_step_4_probs(results, col_mid, curr_y)
    
    # 3. Right Column
    col_right = annotated_frame
    
    # Headers
    cv2.rectangle(col_left, (0,0), (W_COL_SIDE, 50), C_BG_DARK, -1)
    draw_tag(col_left, "LIVE FEED // SOURCE", 10, 35, C_ACCENT_CYAN, (0,0,0))
    
    cv2.rectangle(col_right, (0,0), (W_COL_SIDE, 50), C_BG_DARK, -1)
    draw_tag(col_right, "AUGMENTED REALITY // OUTPUT", 10, 35, C_ACCENT_LIME, (0,0,0))

    # D. ASSEMBLY
    spacer = np.full((H_SCREEN, SPACER_W, 3), (0,0,0), dtype=np.uint8)
    final_display = np.hstack([col_left, spacer, col_mid, spacer, col_right])
    
    cv2.imshow("Neural Vision", final_display)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()