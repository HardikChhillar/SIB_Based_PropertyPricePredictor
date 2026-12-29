import pandas as pd
import numpy as np
from pathlib import Path

# Load test data
test_df = pd.read_csv('../data/test_processed.csv')

print("Creating engineered features for test data...")

# 1. Price per sqft (placeholder)
test_df['price_per_sqft'] = 0

# 2. Total rooms
test_df['total_rooms'] = test_df['bedrooms'] + test_df['bathrooms']

# 3. Bath to bed ratio
test_df['bath_bed_ratio'] = test_df['bathrooms'] / (test_df['bedrooms'] + 1)

# 4. House age
test_df['house_age'] = 2024 - test_df['yr_built']

# 5. Renovation features
test_df['is_renovated'] = (test_df['yr_renovated'] > 0).astype(int)
test_df['years_since_renovation'] = np.where(
    test_df['yr_renovated'] > 0,
    2024 - test_df['yr_renovated'],
    test_df['house_age']
)

# 6. Basement features
test_df['has_basement'] = (test_df['sqft_basement'] > 0).astype(int)
test_df['basement_ratio'] = test_df['sqft_basement'] / (test_df['sqft_living'] + 1)

# 7. Lot to living ratio
test_df['lot_living_ratio'] = test_df['sqft_lot'] / (test_df['sqft_living'] + 1)

# 8. Living area change
test_df['living_area_change'] = test_df['sqft_living'] - test_df['sqft_living15']

# 9. Lot area change
test_df['lot_area_change'] = test_df['sqft_lot'] - test_df['sqft_lot15']

# 10. Premium property
test_df['premium_property'] = (
    (test_df['grade'] >= 10) | 
    (test_df['sqft_living'] >= 3000) |
    (test_df['waterfront'] == 1)
).astype(int)

# 11. Luxury features count
test_df['luxury_features'] = (
    (test_df['waterfront'] == 1).astype(int) +
    (test_df['view'] >= 3).astype(int) +
    (test_df['grade'] >= 11).astype(int) +
    (test_df['condition'] >= 4).astype(int)
)

# Save processed test data
output_path = '../data/test_processed.csv'
test_df.to_csv(output_path, index=False)

print(f"\nProcessed test data saved to: {output_path}")
print(f"Shape: {test_df.shape}")
print(f"\nNew features: {list(test_df.columns[-13:])}")