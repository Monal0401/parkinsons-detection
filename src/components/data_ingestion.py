import pandas as pd
import os


class DataIngestion:
    def __init__(self, data_dir="notebook/data"):
        """
        Initializes the DataIngestion class.
        data_dir: relative path to the folder containing datasets (default: 'notebook/data')
        """
        # Dynamically get project root (two levels up from this file)
        self.project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        self.data_dir = os.path.join(self.project_root, data_dir)

    def initiate_data_ingestion(self):
        """
        Loads the Parkinson's datasets (classification + regression) from the data directory.
        Returns:
            parkinsons_cls (pd.DataFrame): Classification dataset
            parkinsons_reg (pd.DataFrame): Regression dataset
        """

        # File paths
        cls_path = os.path.join(self.data_dir, "parkinsons.data")
        reg_path = os.path.join(self.data_dir, "parkinsons_updrs.data")

        # Check if files exist
        if not os.path.exists(cls_path):
            raise FileNotFoundError(f"❌ Classification dataset not found at {cls_path}")
        if not os.path.exists(reg_path):
            raise FileNotFoundError(f"❌ Regression dataset not found at {reg_path}")

        # Load datasets (let pandas read headers automatically)
        parkinsons_cls = pd.read_csv(cls_path)
        parkinsons_reg = pd.read_csv(reg_path)

        print("✅ Data Ingestion Completed")
        print(f"Classification Dataset Shape: {parkinsons_cls.shape}")
        print(f"Regression Dataset Shape: {parkinsons_reg.shape}")

        return parkinsons_cls, parkinsons_reg


if __name__ == "__main__":
    # Standalone execution (for debugging)
    ingestor = DataIngestion()  # defaults to notebook/data
    cls, reg = ingestor.initiate_data_ingestion()
    print("\nClassification Dataset Preview:")
    print(cls.head())
    print("\nRegression Dataset Preview:")
    print(reg.head())
