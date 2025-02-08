import os
import cv2
import numpy as np
import torch
from segment_anything import sam_model_registry, SamAutomaticMaskGenerator

# Setup device
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

# Checkpoint paths for base and larger models
base_checkpoint = r"C:\Users\samay\Downloads\sam_vit_b_01ec64.pth"   # Base model checkpoint
large_checkpoint = r"C:\Users\samay\Downloads\sam_vit_h_4b8939.pth"  # Larger model checkpoint

def load_mask_generator(checkpoint_path):
    if "vit_b" in checkpoint_path:
        model_type = "vit_b"
    else:
        model_type = "vit_h"
    sam = sam_model_registry[model_type](checkpoint=checkpoint_path).to(device=device)
    return SamAutomaticMaskGenerator(sam)

# Load the base model's mask generator globally
base_mask_generator = load_mask_generator(base_checkpoint)

# Define input/output folders
input_folder = r'C:\Users\samay\VSCODE_Projects\JSSF25\PlantStress_Tomato\final_dataset_tomato\Bacterial_Spot'
output_folder = r'C:\Users\samay\VSCODE_Projects\JSSF25\PlantStress_Tomato\final_mask_dataset_tomato\Bacterial_Spot'

def sharpen_image(image_bgr):
    # Apply an unsharp mask sharpening filter to the image
    blurred = cv2.GaussianBlur(image_bgr, (5, 5), 1.5)
    sharpened = cv2.addWeighted(image_bgr, 1.5, blurred, -0.5, 0)
    return sharpened

def try_generate_valid_mask(image_rgb, image_bgr, mask_generator):
    sam_result = mask_generator.generate(image_rgb)
    masks = np.array([mask['segmentation'] for mask in sam_result])

    if len(masks) == 0:
        return None

    image_size = image_bgr.shape[0] * image_bgr.shape[1]
    min_area = 0.05 * image_size  # 5% of the image area

    center_y, center_x = image_bgr.shape[0] // 2, image_bgr.shape[1] // 2
    square_size = 20
    half_square = square_size // 2

    # Precompute the color mask once (using HSV for green and yellow)
    image_hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    lower_green = np.array([35, 40, 40])
    upper_green = np.array([85, 255, 255])
    lower_yellow = np.array([20, 100, 100])
    upper_yellow = np.array([35, 255, 255])
    green_mask = cv2.inRange(image_hsv, lower_green, upper_green)
    yellow_mask = cv2.inRange(image_hsv, lower_yellow, upper_yellow)
    combined_color_mask = cv2.bitwise_or(green_mask, yellow_mask)

    valid_masks = []
    best_area = 0

    for mask in masks:
        area = np.sum(mask)
        if area < min_area:
            continue

        # Check if the center 20x20 square is at least partially active
        center_square = mask[center_y - half_square:center_y + half_square,
                             center_x - half_square:center_x + half_square]
        if np.any(center_square == 1):
            valid_masks.append(mask)

    # If there are multiple masks centered, combine them
    if len(valid_masks) > 1:
        combined_mask = np.zeros_like(valid_masks[0])
        for mask in valid_masks:
            combined_mask = np.bitwise_or(combined_mask, mask)
        return combined_mask

    # If only one valid mask found, return it
    if valid_masks:
        return valid_masks[0]

    return None

def process_image(filename):
    image_path = os.path.join(input_folder, filename)
    output_path = os.path.join(output_folder, filename)
    
    # Read image
    image_bgr = cv2.imread(image_path)
    
    # Apply sharpening to the image for future use
    sharpened_image_bgr = sharpen_image(image_bgr)
    
    # First, try with the base model (no filters)
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    valid_mask = try_generate_valid_mask(image_rgb, image_bgr, base_mask_generator)
    
    # If no valid mask from the base model, fall back to the larger model (no filters)
    if valid_mask is None:
        print(f"No valid mask from base model for {filename}. Trying larger model with no filters.")
        larger_mask_generator = load_mask_generator(large_checkpoint)
        
        # Try with the original image for the larger model
        valid_mask = try_generate_valid_mask(image_rgb, image_bgr, larger_mask_generator)
    
    # If no valid mask from larger model (no filters), try larger model with sharpening
    if valid_mask is None:
        print(f"No valid mask from larger model with no filters for {filename}. Trying with sharpened image.")
        sharpened_image_rgb = cv2.cvtColor(sharpened_image_bgr, cv2.COLOR_BGR2RGB)
        valid_mask = try_generate_valid_mask(sharpened_image_rgb, sharpened_image_bgr, larger_mask_generator)
    
    # If a valid mask is found, apply it, else save the sharpened image
    if valid_mask is not None:
        # Apply the valid mask to the image (set background to black)
        masked_image = sharpened_image_bgr * valid_mask[:, :, None]
        cv2.imwrite(output_path, masked_image)
    else:
        print(f"Skipping {filename} as no valid mask was found even with larger model.")
        # If no mask, save the sharpened image
        cv2.imwrite(output_path, sharpened_image_bgr)

    torch.cuda.empty_cache()

# List all image files ending with .jpg
image_files = [f for f in os.listdir(input_folder) if f.lower().endswith('.jpg')]
    
for filename in image_files:
    process_image(filename)

print("Processing Complete.")
