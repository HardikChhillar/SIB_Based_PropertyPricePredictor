import os
import requests
import pandas as pd
from PIL import Image
from io import BytesIO
from pathlib import Path
from typing import Optional, Tuple
import logging
import time

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SatelliteDataFetcher:
    """Fetches satellite images based on longitude/latitude coordinates"""
    
    def __init__(self, data_dir: Optional[str] = None, api_key: Optional[str] = None, provider: Optional[str] = None):
        # Default to <project_root>/data regardless of CWD
        if data_dir is None:
            self.data_dir = Path(__file__).resolve().parents[1] / "data"
        else:
            self.data_dir = Path(data_dir).resolve()

        self.train_csv = self.data_dir / "train_processed.csv"

        # Support both test_processed.csv and text_processed.csv
        self.test_csv = self.data_dir / "test_processed.csv"
        if not self.test_csv.exists():
            alt = self.data_dir / "text_processed.csv"
            if alt.exists():
                self.test_csv = alt

        self.train_images_dir = self.data_dir / "train_images"
        self.test_images_dir = self.data_dir / "test_images"
        
        # API key for satellite imagery (Google Maps, Mapbox, etc.)
        self.api_key = api_key or os.getenv("SATELLITE_API_KEY")

        # Choose provider; auto-detect Mapbox if token looks like pk.*
        if provider:
            self.provider = provider
        else:
            if self.api_key and self.api_key.startswith("pk."):
                self.provider = "mapbox"
            else:
                self.provider = "google"

        # Create directories if they don't exist
        self.train_images_dir.mkdir(parents=True, exist_ok=True)
        self.test_images_dir.mkdir(parents=True, exist_ok=True)

        logger.info(f"Data dir: {self.data_dir}")
        logger.info(f"Train CSV: {self.train_csv}")
        logger.info(f"Test CSV:  {self.test_csv}")
        logger.info(f"Provider:  {self.provider}")
    
    def get_satellite_image_url(self, lat: float, lon: float, 
                                zoom: int = 18, size: str = "640x640",
                                provider: Optional[str] = None) -> str:
        """Generate satellite image URL based on coordinates"""
        if not self.api_key:
            raise ValueError("Missing API key. Set SATELLITE_API_KEY or pass api_key to SatelliteDataFetcher.")
        
        prov = provider or self.provider

        if prov == "google":
            # Google Static Maps API
            url = (
                f"https://maps.googleapis.com/maps/api/staticmap?"
                f"center={lat},{lon}"
                f"&zoom={zoom}"
                f"&size={size}"
                f"&maptype=satellite"
                f"&format=jpg"
                f"&key={self.api_key}"
            )
        elif prov == "mapbox":
            # Mapbox Static Images API
            # size like "640x640" or "640x640@2x"
            url = (
                f"https://api.mapbox.com/styles/v1/mapbox/satellite-v9/static/"
                f"{lon},{lat},{zoom}/{size}?"
                f"access_token={self.api_key}"
            )
        else:
            raise ValueError(f"Unsupported provider: {prov}")
        
        return url
    
    def fetch_satellite_image(self, lat: float, lon: float, 
                              save_path: Path, zoom: int = 18, 
                              provider: Optional[str] = None,
                              size: str = "640x640") -> bool:
        """Download satellite image from coordinates and save to disk"""
        try:
            url = self.get_satellite_image_url(lat, lon, zoom, size=size, provider=provider)
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            
            img = Image.open(BytesIO(response.content))
            save_path.parent.mkdir(parents=True, exist_ok=True)
            img.save(save_path)
            logger.info(f"Satellite image saved to {save_path} (lat:{lat}, lon:{lon})")
            return True
        except Exception as e:
            logger.error(f"Error fetching satellite image for ({lat}, {lon}): {e}")
            return False

    def _resolve_lat_lon_cols(self, df: pd.DataFrame) -> Tuple[str, str]:
        lat_col = next((c for c in ["lat", "latitude", "Latitude"] if c in df.columns), None)
        lon_col = next((c for c in ["lon", "long", "longitude", "Longitude"] if c in df.columns), None)
        if not lat_col or not lon_col:
            raise ValueError("CSV must contain latitude/longitude columns (lat/latitude and lon/long/longitude).")
        return lat_col, lon_col
    
    def process_train_data(self, zoom: int = 18, provider: Optional[str] = None, 
                           delay: float = 0.5, limit: Optional[int] = None, size: str = "640x640"):
        """Process train_processed.csv and fetch satellite images"""
        if not self.api_key:
            logger.error("No API key set. Export SATELLITE_API_KEY or pass api_key.")
            return
        if not self.train_csv.exists():
            logger.error(f"Train CSV not found: {self.train_csv}")
            return
        
        df = pd.read_csv(self.train_csv)
        logger.info(f"Loaded {len(df)} rows from {self.train_csv.name}")
        
        lat_col, lon_col = self._resolve_lat_lon_cols(df)
        
        if 'image_path' not in df.columns:
            df['image_path'] = None
        
        for idx, row in df.iterrows():
            if limit is not None and idx >= limit:
                break
                
            if pd.notna(row.get('image_path')) and Path(str(row['image_path'])).exists():
                continue
            
            lat = float(row[lat_col])
            lon = float(row[lon_col])
            
            image_filename = f"train_{idx}_{lat}_{lon}.jpg"
            image_path = self.train_images_dir / image_filename
            
            success = self.fetch_satellite_image(lat, lon, image_path, zoom, provider, size=size)
            if success:
                df.at[idx, 'image_path'] = str(image_path)
            
            time.sleep(delay)
        
        df.to_csv(self.train_csv, index=False)
        logger.info(f"Updated {self.train_csv.name} with image paths")
    
    def process_test_data(self, zoom: int = 18, provider: Optional[str] = None, 
                          delay: float = 0.5, limit: Optional[int] = None, size: str = "640x640"):
        """Process test_processed.csv or text_processed.csv and fetch satellite images"""
        if not self.api_key:
            logger.error("No API key set. Export SATELLITE_API_KEY or pass api_key.")
            return
        if not self.test_csv.exists():
            logger.error(f"Test CSV not found: {self.test_csv}")
            return
        
        df = pd.read_csv(self.test_csv)
        logger.info(f"Loaded {len(df)} rows from {self.test_csv.name}")
        
        lat_col, lon_col = self._resolve_lat_lon_cols(df)
        
        if 'image_path' not in df.columns:
            df['image_path'] = None
        
        for idx, row in df.iterrows():
            if limit is not None and idx >= limit:
                break
                
            if pd.notna(row.get('image_path')) and Path(str(row['image_path'])).exists():
                continue
            
            lat = float(row[lat_col])
            lon = float(row[lon_col])
            
            image_filename = f"test_{idx}_{lat}_{lon}.jpg"
            image_path = self.test_images_dir / image_filename
            
            success = self.fetch_satellite_image(lat, lon, image_path, zoom, provider, size=size)
            if success:
                df.at[idx, 'image_path'] = str(image_path)
            
            time.sleep(delay)
        
        df.to_csv(self.test_csv, index=False)
        logger.info(f"Updated {self.test_csv.name} with image paths")
    
    def fetch_single_location(self, lat: float, lon: float, 
                              output_path: str, zoom: int = 18, 
                              provider: Optional[str] = None, size: str = "640x640") -> bool:
        """Fetch satellite image for a single location"""
        save_path = Path(output_path)
        return self.fetch_satellite_image(lat, lon, save_path, zoom, provider, size=size)


# CLI entry
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Fetch satellite images for train/test CSVs.")
    parser.add_argument("--data-dir", type=str, default=None, help="Path to data directory (defaults to <project>/data).")
    parser.add_argument("--api-key", type=str, default=os.getenv("SATELLITE_API_KEY"), help="API key (overrides env).")
    parser.add_argument("--provider", type=str, default=None, choices=["google", "mapbox"], help="Imagery provider. Default auto-detects by key.")
    parser.add_argument("--zoom", type=int, default=15, help="Zoom level (Mapbox: 0-22).")
    parser.add_argument("--size", type=str, default="640x640", help="Image size (e.g., 640x640 or 640x640@2x for Mapbox).")
    parser.add_argument("--delay", type=float, default=1.0, help="Delay between requests (sec).")
    parser.add_argument("--limit-train", type=int, default=5, help="Limit rows for train (None for all).")
    parser.add_argument("--limit-test", type=int, default=5, help="Limit rows for test (None for all).")
    args = parser.parse_args()

    fetcher = SatelliteDataFetcher(data_dir=args.data_dir, api_key=args.api_key, provider=args.provider)
    fetcher.process_train_data(zoom=args.zoom, provider=args.provider, delay=args.delay, limit=args.limit_train, size=args.size)
    fetcher.process_test_data(zoom=args.zoom, provider=args.provider, delay=args.delay, limit=args.limit_test, size=args.size)