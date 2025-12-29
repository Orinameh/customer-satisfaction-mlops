import logging

import pandas as pd
from zenml import step

class IngestData:
    """
    Class to handle data ingestion from a specified path.
    """
    
    def __init__(self, data_path: str):
        """
        Instantiates the IngestData class.

        Args:
            data_path: Path to the data file.
        """
        
        self.data_path = data_path
        self.logger = logging.getLogger(__name__)

    def get_data(self):
        self.logger.info(f"Reading data from {self.data_path}")
        data = pd.read_csv(self.data_path, index_col=0, parse_dates=True)
        self.logger.info(f"Data shape: {data.shape}")
        return data

@step
def ingest_data(data_path: str) -> pd.DataFrame:
    """
    Ingests data from the specified path.

    Args:
        data_path: Path to the data file.

    Returns:
        pd.DataFrame: The ingested data.
    """
    try:
        ingest_data = IngestData(data_path)
        data = ingest_data.get_data()
        return data
    except Exception as e:
        logging.error(f"Error ingesting data: {e}")
        raise e