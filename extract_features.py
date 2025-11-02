"""
Extract VGG16 features from images and save to pickle file.
This needs TensorFlow to run.
"""
import os
import pickle
import numpy as np
from pathlib import Path
import pandas as pd

# Set up paths
IMAGE_DIR = '../flickr30k_images/flickr30k_images'
RESULTS_CSV = '../flickr30k_images/results.csv'
OUTPUT_PKL = 'data/features.pkl'

def extract_features():
    """Extract VGG16 features from all images."""
    try:
        from tensorflow.keras.applications.vgg16 import VGG16, preprocess_input
        from tensorflow.keras.preprocessing.image import load_img, img_to_array
    except ImportError:
        print("Error: TensorFlow is required to extract features.")
        print("Please install: pip install tensorflow")
        return
    
    print("Loading VGG16 model...")
    model = VGG16()
    model = tensorflow.keras.models.Model(inputs=model.inputs, outputs=model.layers[-2].output)
    
    print("Loading image IDs from CSV...")
    df = pd.read_csv(RESULTS_CSV)
    # Get unique image IDs
    image_ids = df['image_id'].apply(lambda x: str(x).split('.')[0]).unique()
    
    print(f"Found {len(image_ids)} unique images")
    print("Extracting features...")
    
    features = {}
    for i, image_id in enumerate(image_ids):
        if i % 100 == 0:
            print(f"Progress: {i}/{len(image_ids)}")
        
        img_path = os.path.join(IMAGE_DIR, f"{image_id}.jpg")
        if not os.path.exists(img_path):
            continue
        
        try:
            # Load and preprocess image
            image = load_img(img_path, target_size=(224, 224))
            image = img_to_array(image)
            image = image.reshape((1, image.shape[0], image.shape[1], image.shape[2]))
            image = preprocess_input(image)
            
            # Extract features
            feature = model.predict(image, verbose=0)
            features[image_id] = feature
        except Exception as e:
            print(f"Error processing {image_id}: {e}")
            continue
    
    # Save features
    os.makedirs(os.path.dirname(OUTPUT_PKL), exist_ok=True)
    with open(OUTPUT_PKL, 'wb') as f:
        pickle.dump(features, f)
    
    print(f"\nFeatures saved to {OUTPUT_PKL}")
    print(f"Total images processed: {len(features)}")

if __name__ == '__main__':
    # Import tensorflow here to give better error message
    try:
        import tensorflow
    except ImportError:
        print("Error: TensorFlow not installed.")
        print("Please install: pip install tensorflow")
        print("\nAlternatively, use the data_aug.ipynb notebook to extract features.")
        exit(1)
    
    extract_features()

