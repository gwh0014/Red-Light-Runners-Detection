import pandas as pd
import os
import cv2
import shutil

# --- CONFIGURATION ---
lisa_root_path = r'C:/Users/aubur/.cache/kagglehub/datasets/mbornoe/lisa-traffic-light-dataset/versions/2'
yolo_dataset_path = 'LISA_YOLO_Dataset'
annotations_root_path = os.path.join(lisa_root_path, 'Annotations', 'Annotations')

train_folders = ['dayTrain', 'nightTrain']
val_folders = ['daySequence1', 'daySequence2', 'nightSequence1', 'nightSequence2']

class_mapping = {
    'go': 0, 'warning': 1, 'stop': 2, 'goLeft': 3, 'stopLeft': 4, 'warningLeft': 5
}

# --- SCRIPT LOGIC ---

if os.path.exists(yolo_dataset_path):
    shutil.rmtree(yolo_dataset_path)
    print(f"Removed existing dataset folder: {yolo_dataset_path}")

os.makedirs(os.path.join(yolo_dataset_path, 'train', 'images'), exist_ok=True)
os.makedirs(os.path.join(yolo_dataset_path, 'train', 'labels'), exist_ok=True)
os.makedirs(os.path.join(yolo_dataset_path, 'val', 'images'), exist_ok=True)
os.makedirs(os.path.join(yolo_dataset_path, 'val', 'labels'), exist_ok=True)

def process_data(source_folders, split_name):
    print(f"\nProcessing folders for '{split_name}' split...")
    total_files_copied = 0

    for folder_name in source_folders:
        image_search_path = os.path.join(lisa_root_path, folder_name)
        if not os.path.exists(image_search_path):
            continue

        for dirpath, _, filenames in os.walk(image_search_path):
            if os.path.basename(dirpath) == 'frames':
                clip_dir_path = os.path.dirname(dirpath)
                clip_name = os.path.basename(clip_dir_path)
                
                # Logic to determine the correct annotation CSV path
                annotation_csv = ''
                if "Train" in folder_name or "Sequence" in clip_name:
                    ann_folder_path = os.path.join(annotations_root_path, folder_name)
                    if not os.path.exists(os.path.join(ann_folder_path, clip_name)):
                        ann_folder_path = annotations_root_path
                    annotation_csv = os.path.join(ann_folder_path, clip_name, 'frameAnnotationsBOX.csv')
                
                if not os.path.exists(annotation_csv):
                    print(f"  - Warning: Annotation CSV not found for clip '{clip_name}'. Skipping.")
                    continue
                
                print(f"  - Processing clip: {clip_name}")
                try:
                    annotations_df = pd.read_csv(annotation_csv, sep=';', on_bad_lines='skip')
                    # *** THIS IS THE KEY FIX ***
                    # Create a new column with just the base filename for robust matching
                    annotations_df['base_filename'] = annotations_df['Filename'].apply(os.path.basename)
                    grouped = annotations_df.groupby('base_filename')
                except Exception as e:
                    print(f"    - Error reading CSV {annotation_csv}: {e}")
                    continue

                clip_images_processed = 0
                for img_filename in filenames:
                    if not img_filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                        continue
                    
                    # Now we match using only the base filename
                    key_filename = img_filename
                    
                    if key_filename in grouped.groups:
                        full_img_path = os.path.join(dirpath, img_filename)
                        image = cv2.imread(full_img_path)
                        if image is None: continue
                        img_height, img_width, _ = image.shape
                        
                        group = grouped.get_group(key_filename)
                        yolo_annotations = []

                        for _, row in group.iterrows():
                            class_name, x1, y1, x2, y2 = row['Annotation tag'], row['Upper left corner X'], row['Upper left corner Y'], row['Lower right corner X'], row['Lower right corner Y']
                            if class_name not in class_mapping: continue
                            
                            class_id = class_mapping[class_name]
                            box_width, box_height = x2 - x1, y2 - y1
                            x_center, y_center = (x1 + box_width / 2) / img_width, (y1 + box_height / 2) / img_height
                            norm_width, norm_height = box_width / img_width, box_height / img_height
                            
                            yolo_annotations.append(f"{class_id} {x_center:.6f} {y_center:.6f} {norm_width:.6f} {norm_height:.6f}")

                        if yolo_annotations:
                            unique_img_name = f"{folder_name}_{clip_name}_{img_filename}"
                            img_dest_path = os.path.join(yolo_dataset_path, split_name, 'images', unique_img_name)
                            label_dest_path = os.path.join(yolo_dataset_path, split_name, 'labels', os.path.splitext(unique_img_name)[0] + '.txt')
                            
                            with open(label_dest_path, 'w') as f:
                                f.write('\n'.join(yolo_annotations))
                            shutil.copy2(full_img_path, img_dest_path)
                            clip_images_processed += 1
                
                if clip_images_processed > 0:
                    print(f"    ✓ Processed and copied {clip_images_processed} image-label pairs.")
                total_files_copied += clip_images_processed

    print(f"--- Finished '{split_name}' split. Total files copied: {total_files_copied} ---")

# Run the processing for both splits
process_data(train_folders, 'train')
process_data(val_folders, 'val')

print("\n--- All Done! ---")
print(f"YOLO dataset created at: {yolo_dataset_path}")