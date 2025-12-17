import cv2
import numpy as np
import os
import json
from ultralytics import YOLO

# ------------- CONFIG ----------------
IMAGE_PATH = "image-backed.png"
MODEL_PATH = "FastSAM-x.pt"
OUTPUT_DIR = "parallax_output"
DEVICE = "cpu"   # or "cuda"
# -------------------------------------

# Load model
model = YOLO(MODEL_PATH)

# Load input image
image = cv2.imread(IMAGE_PATH)
h, w = image.shape[:2]

# Run segment-everything prediction
results = model.predict(
    IMAGE_PATH,
    task="segment",
    retina_masks=True,
    imgsz=1024,
    device=DEVICE,
    conf=0.25,
    iou=0.7
)

# Extract segmentation masks
masks = results[0].masks.data.cpu().numpy()

# Create output directories
components_dir = os.path.join(OUTPUT_DIR, "components")
os.makedirs(components_dir, exist_ok=True)
print(f"Found {len(masks)} components")

# Analyze components for depth ordering
component_data = []

for i, mask in enumerate(masks):
    # Convert mask to uint8
    mask_uint8 = mask.astype(np.uint8)
    
    # Resize mask to original size
    mask_resized = cv2.resize(mask_uint8, (w, h), interpolation=cv2.INTER_NEAREST)
    
    # Calculate component properties for depth ordering
    y_coords, x_coords = np.where(mask_resized > 0)
    
    if len(y_coords) == 0:
        continue
    
    # Get bounding box
    x_min, x_max = x_coords.min(), x_coords.max()
    y_min, y_max = y_coords.min(), y_coords.max()
    
    # Calculate properties
    area = np.sum(mask_resized > 0)
    center_x = (x_min + x_max) / 2
    center_y = (y_min + y_max) / 2
    
    # Depth heuristic: larger objects and objects lower in the image tend to be closer
    # Normalized position (0 = top, 1 = bottom)
    normalized_y = center_y / h
    # Normalized size (0 = small, 1 = large)
    normalized_size = area / (w * h)
    
    # Calculate depth score (higher = closer to camera)
    # Weight: 60% vertical position, 40% size
    depth_score = (normalized_y * 0.6) + (normalized_size * 0.4)
    
    # Make transparent PNG
    rgba = cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)
    rgba[mask_resized == 0] = (0, 0, 0, 0)
    
    # Crop to bounding box with padding
    padding = 10
    x_min = max(0, x_min - padding)
    x_max = min(w, x_max + padding)
    y_min = max(0, y_min - padding)
    y_max = min(h, y_max + padding)
    
    cropped = rgba[y_min:y_max, x_min:x_max]
    
    out_file = f"component_{i+1}.png"
    cv2.imwrite(os.path.join(components_dir, out_file), cropped)
    
    component_data.append({
        'id': i + 1,
        'filename': out_file,
        'x': int(x_min),
        'y': int(y_min),
        'width': int(x_max - x_min),
        'height': int(y_max - y_min),
        'center_x': float(center_x),
        'center_y': float(center_y),
        'depth_score': float(depth_score),
        'area': int(area),
        'image_width': w,
        'image_height': h
    })

# Sort by depth (back to front)
component_data.sort(key=lambda x: x['depth_score'])

# Assign z-index (back to front)
for idx, comp in enumerate(component_data):
    comp['z_index'] = idx

# Save background image
bg_path = os.path.join(OUTPUT_DIR, "background.jpg")
cv2.imwrite(bg_path, image)

# Save component data
with open(os.path.join(OUTPUT_DIR, 'components.json'), 'w') as f:
    json.dump(component_data, f, indent=2)

print(f"Extracted {len(component_data)} components")
print(f"Components saved in: {components_dir}")

# Generate HTML content
def generate_component_html(components, image_width, image_height):
    html_parts = []
    total = len(components)
    
    for comp in components:
        # Calculate depth class based on position in sorted array
        depth_ratio = comp['z_index'] / max(total - 1, 1)
        
        if depth_ratio < 0.33:
            depth_class = "depth-back"
        elif depth_ratio < 0.66:
            depth_class = "depth-mid"
        else:
            depth_class = "depth-front"
        
        # Normalized depth for parallax (0 to 1)
        depth_value = depth_ratio
        
        # Animation delay for staggered entrance
        delay = comp['z_index'] * 0.05
        
        # Convert pixel positions to percentages
        left_percent = (comp['x'] / image_width) * 100
        top_percent = (comp['y'] / image_height) * 100
        width_percent = (comp['width'] / image_width) * 100
        height_percent = (comp['height'] / image_height) * 100
        
        html_parts.append(f'''
        <div class="component {depth_class}" 
             data-depth="{depth_value:.2f}"
             style="left: {left_percent:.2f}%; 
                    top: {top_percent:.2f}%; 
                    width: {width_percent:.2f}%; 
                    height: {height_percent:.2f}%;
                    z-index: {comp['z_index']};
                    animation-delay: {delay:.2f}s;">
            <img src="components/{comp['filename']}" alt="Component {comp['id']}">
        </div>''')
    
    return '\n'.join(html_parts)

# Generate HTML
html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Parallax Depth Scene</title>
    <link href="https://fonts.googleapis.com/css2?family=Bebas+Neue&family=Space+Mono:wght@400;700&display=swap" rel="stylesheet">
    <style>
        * {{
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }}

        body {{
            font-family: 'Space Mono', monospace;
            overflow-x: hidden;
            overflow-y: auto;
            background: #0a0a0a;
            color: #fff;
            min-height: 100vh;
        }}

        .scene-wrapper {{
            width: 100%;
            min-height: 100vh;
            padding: 20px 0;
        }}

        .scene-container {{
            position: relative;
            width: 100%;
            height: 0;
            padding-bottom: {(h/w)*100:.2f}%; /* Maintain original aspect ratio */
            overflow: hidden;
            background: #000;
        }}

        .scene-content {{
            position: absolute;
            top: 0;
            left: 0;
            width: 100%;
            height: 100%;
        }}

        .scene-container.fullscreen {{
            position: fixed;
            top: 0;
            left: 0;
            width: 100vw;
            height: 100vh;
            padding-bottom: 0;
        }}

        @media (max-width: 768px) {{
            .scene-wrapper {{
                padding: 10px 0;
            }}
            
            .controls {{
                top: 10px;
                left: 10px;
                padding: 15px;
                font-size: 10px;
            }}
            
            .controls h3 {{
                font-size: 18px;
                margin-bottom: 10px;
            }}
            
            .control-item input[type="range"] {{
                width: 150px;
            }}
        }}

        .background {{
            position: absolute;
            top: 0;
            left: 0;
            width: 100%;
            height: 100%;
            background-image: url('background.jpg');
            background-size: cover;
            background-position: center;
            filter: brightness(0.7) blur(3px);
            transform-origin: center;
        }}

        .component {{
            position: absolute;
            transition: filter 0.3s ease;
            will-change: transform;
            transform-origin: center;
        }}

        .component img {{
            display: block;
            width: 100%;
            height: 100%;
            object-fit: contain;
        }}

        /* Depth-based styling */
        .depth-back {{
            filter: brightness(0.6) contrast(0.8) blur(2px);
            opacity: 0.7;
        }}

        .depth-mid {{
            filter: brightness(0.85) contrast(0.9) blur(0.5px);
            opacity: 0.9;
        }}

        .depth-front {{
            filter: brightness(1.1) contrast(1.1) drop-shadow(0 10px 30px rgba(0, 0, 0, 0.6));
            opacity: 1;
        }}

        .component:hover {{
            filter: brightness(1.2) contrast(1.15) drop-shadow(0 15px 40px rgba(255, 255, 255, 0.3)) !important;
            z-index: 9999 !important;
        }}

        .controls {{
            position: fixed;
            top: 20px;
            left: 20px;
            background: rgba(10, 10, 10, 0.9);
            padding: 20px;
            border-radius: 8px;
            border: 1px solid #333;
            z-index: 10000;
            backdrop-filter: blur(10px);
        }}

        .controls h3 {{
            font-family: 'Bebas Neue', sans-serif;
            font-size: 24px;
            letter-spacing: 2px;
            margin-bottom: 15px;
            color: #00ff88;
            text-transform: uppercase;
        }}

        .control-item {{
            margin-bottom: 12px;
        }}

        .control-item label {{
            display: block;
            font-size: 11px;
            margin-bottom: 5px;
            color: #888;
            text-transform: uppercase;
            letter-spacing: 1px;
        }}

        .control-item input[type="range"] {{
            width: 200px;
            accent-color: #00ff88;
        }}

        .control-item input[type="checkbox"] {{
            margin-right: 8px;
            accent-color: #00ff88;
        }}

        .info {{
            position: fixed;
            bottom: 20px;
            left: 20px;
            background: rgba(10, 10, 10, 0.9);
            padding: 15px 20px;
            border-radius: 8px;
            border: 1px solid #333;
            font-size: 11px;
            color: #888;
            backdrop-filter: blur(10px);
        }}

        .info strong {{
            color: #00ff88;
        }}

        @keyframes fadeIn {{
            from {{
                opacity: 0;
                transform: translateY(20px);
            }}
            to {{
                opacity: 1;
                transform: translateY(0);
            }}
        }}

        .component {{
            animation: fadeIn 0.8s ease forwards;
        }}
    </style>
</head>
<body>
    <div class="controls">
        <h3>Parallax Controls</h3>
        <div class="control-item">
            <label>Parallax Intensity</label>
            <input type="range" id="intensity" min="0" max="100" value="50">
        </div>
        <div class="control-item">
            <label>Depth Separation</label>
            <input type="range" id="separation" min="0" max="100" value="50">
        </div>
        <div class="control-item">
            <input type="checkbox" id="autoRotate">
            <label style="display: inline;">Auto Rotate</label>
        </div>
        <div class="control-item">
            <button id="fullscreenBtn" style="width: 100%; padding: 8px; background: #00ff88; color: #0a0a0a; border: none; border-radius: 4px; cursor: pointer; font-family: 'Space Mono', monospace; font-weight: 700; text-transform: uppercase; font-size: 11px; letter-spacing: 1px;">Toggle Fullscreen</button>
        </div>
    </div>

    <div class="info">
        <strong>Components:</strong> {len(component_data)} | <strong>Move your mouse</strong> to see parallax depth effect
    </div>

    <div class="scene-wrapper">
        <div class="scene-container" id="scene">
            <div class="scene-content">
                <div class="background" data-depth="0.2"></div>
                {generate_component_html(component_data, w, h)}
            </div>
        </div>
    </div>

    <script>
        const scene = document.getElementById('scene');
        const background = document.querySelector('.background');
        const components = document.querySelectorAll('.component');
        const intensitySlider = document.getElementById('intensity');
        const separationSlider = document.getElementById('separation');
        const autoRotateCheck = document.getElementById('autoRotate');
        const fullscreenBtn = document.getElementById('fullscreenBtn');
        
        let mouseX = 0.5;
        let mouseY = 0.5;
        let currentX = 0.5;
        let currentY = 0.5;
        let intensity = 0.5;
        let separation = 0.5;
        let autoRotate = false;
        let autoRotateAngle = 0;

        intensitySlider.addEventListener('input', (e) => {{
            intensity = e.target.value / 100;
        }});

        separationSlider.addEventListener('input', (e) => {{
            separation = e.target.value / 100;
        }});

        autoRotateCheck.addEventListener('change', (e) => {{
            autoRotate = e.target.checked;
        }});

        fullscreenBtn.addEventListener('click', () => {{
            scene.classList.toggle('fullscreen');
        }});

        scene.addEventListener('mousemove', (e) => {{
            const rect = scene.getBoundingClientRect();
            mouseX = (e.clientX - rect.left) / rect.width;
            mouseY = (e.clientY - rect.top) / rect.height;
        }});

        scene.addEventListener('mouseleave', () => {{
            mouseX = 0.5;
            mouseY = 0.5;
        }});

        function animate() {{
            // Smooth interpolation
            currentX += (mouseX - currentX) * 0.1;
            currentY += (mouseY - currentY) * 0.1;

            if (autoRotate) {{
                autoRotateAngle += 0.005;
                currentX = 0.5 + Math.cos(autoRotateAngle) * 0.3;
                currentY = 0.5 + Math.sin(autoRotateAngle) * 0.3;
            }}

            const offsetX = (currentX - 0.5) * 100 * intensity;
            const offsetY = (currentY - 0.5) * 100 * intensity;

            // Update background
            const bgDepth = 0.2;
            background.style.transform = `translate(${{offsetX * bgDepth}}px, ${{offsetY * bgDepth}}px) scale(1.1)`;

            // Update components
            components.forEach((component) => {{
                const depth = parseFloat(component.dataset.depth);
                const depthMultiplier = 1 + (depth * separation);
                
                const x = offsetX * depth * depthMultiplier;
                const y = offsetY * depth * depthMultiplier;
                const scale = 1 + (depth * 0.05 * separation);
                
                component.style.transform = `translate(${{x}}px, ${{y}}px) scale(${{scale}})`;
            }});

            requestAnimationFrame(animate);
        }}

        animate();
    </script>
</body>
</html>"""


# Write HTML file
html_path = os.path.join(OUTPUT_DIR, 'index.html')
with open(html_path, 'w') as f:
    f.write(html_content)

print(f"\n✓ Generated parallax webpage: {html_path}")
print(f"✓ Open the file in your browser to see the depth effect!")
print(f"\nDepth layers created:")
print(f"  - Background: Blurred base image")
total_components = len(component_data)
print(f"  - Back layer: {sum(1 for c in component_data if c['z_index'] < total_components * 0.33)} components (darker, more blur)")
print(f"  - Mid layer: {sum(1 for c in component_data if total_components * 0.33 <= c['z_index'] < total_components * 0.66)} components (medium)")
print(f"  - Front layer: {sum(1 for c in component_data if c['z_index'] >= total_components * 0.66)} components (bright, sharp, shadows)")
