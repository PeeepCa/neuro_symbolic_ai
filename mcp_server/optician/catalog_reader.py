"""
Catalog Reader for Symboliq Optician.
Provides lightweight, read-only access to the glasses catalog.
"""

import pandas as pd
from pathlib import Path
from typing import List, Dict, Optional

class CatalogReader:
    """Read-only access to the glasses catalog."""
    
    def __init__(self, data_dir: str = "mcp_server/optician/data"):
        self.data_dir = Path(data_dir)
        self.catalog_path = self.data_dir / "catalog.csv"
        
    def get_catalog(self) -> List[Dict]:
        """Load catalog from CSV."""
        if not self.catalog_path.exists():
            return []
        try:
            df = pd.read_csv(self.catalog_path)
            df = df.fillna("")
            return df.to_dict('records')
        except Exception as e:
            # Silent failure for empty/missing catalog is preferred in production?
            # Or log it? We don't have logger here yet.
            return []
