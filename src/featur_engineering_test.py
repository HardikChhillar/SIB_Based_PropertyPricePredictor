import torch
import torch.nn as nn
from torchvision import models, transforms
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm

class SatelliteImageDataset(Dataset):
    """Dataset for loading satellite images from CSV"""
    def __init__(self, csv_path, transform=None):
        self.df = pd.read_csv(csv_path)
        self.transform = transform
        # Filter rows with valid images
        self.df = self.df[self.df['image_path'].notna()]
        
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = row['image_path']
        
        try:
            image = Image.open(img_path).convert('RGB')
            if self.transform:
                image = self.transform(image)
            return image, idx, row['id']
        except Exception as e:
            print(f"Error loading {img_path}: {e}")
            # Return black image as fallback
            return torch.zeros((3, 224, 224)), idx, row['id']

class CNNFeatureExtractor:
    """Extract features using pretrained ResNet50"""
    def __init__(self, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        
        # Load pretrained ResNet50
        resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        # Remove final classification layer
        self.model = nn.Sequential(*list(resnet.children())[:-1])
        self.model.to(device)
        self.model.eval()
        
        # Image preprocessing
        self.transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
        
    def extract_features(self, csv_path, batch_size=32, output_path=None):
        """Extract CNN features from images in CSV"""
        dataset = SatelliteImageDataset(csv_path, transform=self.transform)
        dataloader = DataLoader(dataset, batch_size=batch_size, 
                                shuffle=False, num_workers=4)
        
        features_list = []
        indices_list = []
        ids_list = []
        
        with torch.no_grad():
            for images, indices, ids in tqdm(dataloader, desc="Extracting features"):
                images = images.to(self.device)
                features = self.model(images)
                # Flatten from (batch, 2048, 1, 1) to (batch, 2048)
                features = features.squeeze(-1).squeeze(-1)
                
                features_list.append(features.cpu().numpy())
                indices_list.extend(indices.numpy())
                ids_list.extend(ids.numpy())
        
        # Concatenate all batches
        all_features = np.vstack(features_list)
        
        # Create DataFrame with features
        feature_cols = [f'cnn_feature_{i}' for i in range(all_features.shape[1])]
        features_df = pd.DataFrame(all_features, columns=feature_cols)
        features_df['id'] = ids_list
        
        if output_path:
            features_df.to_csv(output_path, index=False)
            print(f"Saved CNN features to {output_path}")
        
        return features_df

# Usage
if __name__ == "__main__":
    # Get project root directory
    project_root = Path(__file__).parent.parent
    
    print("="*80)
    print("EXTRACTING CNN FEATURES FOR TEST DATA")
    print("="*80)
    
    # Initialize feature extractor
    extractor = CNNFeatureExtractor()
    
    # Path to test processed CSV
    test_csv = project_root / "data" / "test_processed.csv"
    
    # Check if file exists
    if not test_csv.exists():
        print(f"Error: Test CSV not found at {test_csv}")
        exit(1)
    
    print(f"\nLoading test data from: {test_csv}")
    
    # Extract features for test data
    test_features = extractor.extract_features(
        test_csv,
        batch_size=32,
        output_path=project_root / "data" / "test_cnn_features.csv"
    )
    
    print(f"\n{'='*80}")
    print("EXTRACTION COMPLETE")
    print("="*80)
    print(f"Extracted {test_features.shape[1]-1} CNN features")
    print(f"Total test samples: {len(test_features)}")
    print(f"Output saved to: {project_root / 'data' / 'test_cnn_features.csv'}")
    print("="*80)