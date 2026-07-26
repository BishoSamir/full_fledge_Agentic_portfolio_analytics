import pandas as pd
import numpy as np
import json
class CustomJSONEncoder(json.JSONEncoder):
    def default(self, obj):
        if pd.api.types.is_scalar(obj) and pd.isna(obj):
            return None
        elif isinstance(obj, pd.Timestamp):
            return obj.isoformat()
        elif hasattr(obj, 'isoformat'): # Handles datetime and dates
            return obj.isoformat()
        elif isinstance(obj, pd.Period):
            return str(obj)
        elif isinstance(obj, np.ndarray) or hasattr(obj, 'tolist'):
            return obj.tolist()
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, pd.DataFrame):
            return obj.to_dict(orient='records')
        elif isinstance(obj, pd.Series):
            return obj.to_dict()
        elif isinstance(obj, set):
            return list(obj)
        
        # Catch custom pandas index or arrays (like DatetimeArray)
        try:
            return list(obj)
        except TypeError:
            pass
            
        return super().default(obj)