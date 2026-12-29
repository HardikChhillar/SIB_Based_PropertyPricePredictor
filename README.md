# House price prediction from property data and satellite images

A two-branch PyTorch network: ResNet50 features from a satellite image of each property, plus tabular features, predict its price.

## Status: no valid accuracy figure
An earlier version of this README reported R² 0.86. **Please disregard it, and the 0.82 in the notebook output.**
- `price_per_sqft` is computed as price ÷ living area and fed to the model together with living area, so the inputs contain the answer (target leakage).
- During training, the validation loss compares log-price outputs with raw prices, so early stopping did not work.
- Test rows have `price_per_sqft` set to 0, so test predictions do not match the training inputs.

To get a real figure: remove every price-derived column, log-transform the validation target, keep a test set that training never sees, and retrain.

## Setup
    pip install -r requirements.txt

The housing data and images are **not included**, so the notebooks do not run from a clean clone.

## Usage
1. `src/data_fetcher.py` downloads satellite images for each latitude and longitude (needs a map API key).
2. `src/preprocessing_data_image.ipynb` explores the data and builds features.
3. `src/model_training.ipynb` extracts image features and trains the models.

## Model
| Branch | Layers |
|---|---|
| Image (2048 ResNet50 features) | 512, 256, 128 |
| Table (31 features) | 128, 64 |
| Fusion (192) | 512, 256, 128, 1 (log price) |

## Limitations
No tests, no saved model, no explainability code, and no reproducible results.
