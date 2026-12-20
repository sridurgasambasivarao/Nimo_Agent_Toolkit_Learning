import pandas as pd
import os
import json
import numpy as np
from typing import Optional
from pydantic import BaseModel, Field
from nat.data_models.function import FunctionBaseConfig
from nat.builder.builder import Builder
from nat.builder.function_info import FunctionInfo
from nat.cli.register_workflow import register_function

# Set your global path (or read from environment variable)
DATA_PATH = os.getenv("CLIMATE_DATA_PATH", "temperature_annual.csv")

# The dataframe contains NOAA's annual temperature anomaly data—deviations from the 20th-century average temperature. 
# Positive values mean warmer than average, negative means cooler.
def load_climate_data(file_path: str = "temperature_annual.csv") -> pd.DataFrame:
    """
    Load climate temperature data from CSV file.
    
    Args:
        file_path: Path to the CSV file (monthly or annual)
        
    Returns:
        DataFrame with temperature data
    """
    df = pd.read_csv(file_path)
    return df

def calculate_statistics(df: pd.DataFrame, country: Optional[str] = None, start_year: Optional[int] = None, end_year: Optional[int] = None) -> str:
    """
    Calculate basic statistics from temperature data.
    
    Args:
        df: DataFrame with temperature data
        country: Optional country name to filter by
        
    Returns:
        JSON string with statistics
    """
    # Filter by country if specified
    if country and 'country_name' in df.columns:
        df = df[df['country_name'] == country]
        if start_year is not None: 
            df = df[df['year'] >= start_year]
        if end_year is not None:
            df = df[df['year'] <= end_year]
        if df.empty:
            return json.dumps({"error": f"No data found for country: {country}"})
    
    # Determine temperature column
    temp_col = 'annual_temperature' if 'annual_temperature' in df.columns else 'temperature'
    
    stats = {
        "mean_temperature": round(float(df[temp_col].mean()), 2),
        "min_temperature": round(float(df[temp_col].min()), 2),
        "max_temperature": round(float(df[temp_col].max()), 2),
        "std_deviation": round(float(df[temp_col].std()), 2),
        "num_records": len(df)
    }
    
    # Calculate trend if we have yearly data
    if 'year' in df.columns and 'annual_temperature' in df.columns:
        yearly_global = df.groupby('year')['annual_temperature'].mean()
        if len(yearly_global) > 1:
            years = yearly_global.index.values
            temps = yearly_global.values
            z = np.polyfit(years, temps, 1)
            stats['trend_per_decade'] = round(float(z[0] * 10), 3)
            stats['years_analyzed'] = f"{years.min()}-{years.max()}"
    
    if country:
        stats['country'] = country
        
    return json.dumps(stats, indent=2)

class CalculateStatsInput(BaseModel):
    country: str = Field(
        default="",
        description="Country name to filter by (e.g., 'United States', 'France'). Leave empty for global statistics."
    )
    start_year: int = Field(
        default=None,
        description="Start year for the analysis period."
    )
    end_year: int = Field(
        default=None,
        description="End year for the analysis period."
    )

class CalculateStatisticsConfig(FunctionBaseConfig, name="simple_calculate_statistics"):  
    """Configuration for calculating climate statistics."""
    pass

@register_function(config_type=CalculateStatisticsConfig)
async def calculate_statistics_tool(config: CalculateStatisticsConfig, builder: Builder):
    """Register tool for calculating climate statistics."""
    df = load_climate_data(DATA_PATH)
    
    async def _wrapper(country: str = None, start_year: int = None, end_year: int = None) -> str:
        
        result = calculate_statistics(df, country, start_year, end_year)
        return result
    
    yield FunctionInfo.from_fn(
        _wrapper,
        input_schema=CalculateStatsInput,
        description=(
            "Calculate ONLY high-level aggregate temperature statistics (mean, min, max, "
            "std_deviation, trend_per_decade, years_analyzed) globally or for a country if specified for a given time range."
            "Does NOT provide weather station counts, station names, or individual records. Use "
            "filter_country for station-level details."
        )
    )
