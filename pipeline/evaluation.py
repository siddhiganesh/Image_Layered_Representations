from PIL import Image
import numpy as np
from typing import Tuple
from utils.image_utils import load_image
from pathlib import Path
from typing import Dict

class Evaluator:
    """
    Calculates standard image quality metrics (MSE, MAE) for reconstruction.
    """
    def __init__(self):
        print("⚙️ Evaluator initialized.")

    def calculate_metrics(self, original_image: Image.Image, reconstructed_image: Image.Image) -> Dict[str, float]:
        """
        Calculates Mean Absolute Error (MAE) and Mean Squared Error (MSE) 
        between the original and reconstructed images.

        Args:
            original_image: The original RGB image (PIL Image).
            reconstructed_image: The reconstructed RGB image (PIL Image).

        Returns:
            A dictionary containing MAE and MSE values.
        """
        print("📈 Calculating reconstruction metrics (MAE, MSE)...")
        
        try:
            # Convert to numpy arrays for calculation
            original_np = np.array(original_image.convert("RGB"))
            reconstructed_np = np.array(reconstructed_image.convert("RGB"))
            
            if original_np.shape != reconstructed_np.shape:
                raise ValueError("Image shapes do not match for metric calculation.")

            # Calculate differences
            diff = original_np.astype(float) - reconstructed_np.astype(float)
            
            # Calculate MAE (Mean Absolute Error)
            mae = np.mean(np.abs(diff))
            
            # Calculate MSE (Mean Squared Error)
            mse = np.mean(diff**2)
            
            metrics = {
                "MAE": float(mae),
                "MSE": float(mse)
            }
            
            print(f"✅ Metrics calculated: MAE={metrics['MAE']:.2f}, MSE={metrics['MSE']:.2f}")
            return metrics

        except Exception as e:
            print(f"❌ Error calculating metrics: {e}")
            return {"MAE": np.nan, "MSE": np.nan}

if __name__ == '__main__':
    # Simple unit test for evaluation
    print("Running evaluation unit tests...")
    try:
        from utils.image_utils import load_image
        
        # Setup dummy data (Near perfect reconstruction)
        original_path = Path("test_eval_orig.jpg")
        reconstructed_path = Path("test_eval_recon.png")
        
        test_img = Image.new('RGB', (100, 100), color = 'red')
        test_img.save(original_path)
        
        # Create an identical reconstructed image (zero error)
        reconstructed_img = Image.open(original_path) 
        reconstructed_img.save(reconstructed_path)
        
        evaluator = Evaluator()
        metrics = evaluator.calculate_metrics(test_img, reconstructed_img)
        
        print(f"Test 1: Metrics calculated. MAE={metrics['MAE']:.4f}, MSE={metrics['MSE']:.4f}")
        assert metrics['MAE'] < 1e-6
        
    except Exception as e:
        print(f"Evaluation test failed: {e}")
