import json
from .stats_tool import load_climate_data, DATA_PATH
import pandas as pd
from pydantic import BaseModel, Field
from nat.builder.builder import Builder
from nat.builder.function_info import FunctionInfo
from nat.cli.register_workflow import register_function
from nat.data_models.function import FunctionBaseConfig


def filter_by_country(df: pd.DataFrame, country_name: str) -> pd.DataFrame:
    """
    Filter a DataFrame for a specific country and return summary information.

    This function searches the given DataFrame for rows where the 'country_name' column
    matches the provided country_name. If no matching rows are found, it returns a JSON
    string containing an error message. Otherwise, it returns a dictionary summarizing
    the country's station data.

    Summary includes:
        - country: The name of the country.
        - stations: Number of unique station IDs.
        - records: Total number of matching records.
        - years: Range of years covered by the data (min-max).
        - stations_list: List of unique stations with their IDs and names.
    
    Args:
        df: Temperature data DataFrame
        country_name: Country name (e.g., 'United States', 'France')
        
    Returns:
        Filtered DataFrame as JSON string
    """
    filtered = df[df['country_name'] == country_name]
    
    if filtered.empty:
        return json.dumps({"error": f"No data found for country: {country_name}"})
    
    # Return summary info
    result = {
        "country": country_name,
        "stations": filtered['station_id'].nunique(),
        "records": len(filtered),
        "years": f"{filtered['year'].min()}-{filtered['year'].max()}",
        "stations_list": filtered[['station_id', 'name']].drop_duplicates().to_dict('records')
    }
    
    return json.dumps(result, indent=2)

# 1. Define the input schema (only expose parameters the LLM should provide)
class FilterByCountryInput(BaseModel):
    country_name: str = Field(
        description="Country name to filter temperature data by (e.g., 'United States', 'France')."
    )

# 2. Define the NAT configuration class
class FilterByCountryConfig(FunctionBaseConfig, name="simple_filter_by_country"):
    """Configuration for filtering climate data by country."""
    pass

# 3. Register the NAT tool
@register_function(config_type=FilterByCountryConfig)
async def filter_by_country_tool(config: FilterByCountryConfig, builder: Builder):
    """Register tool for filtering temperature data by country."""
    df = load_climate_data(DATA_PATH)
    
    async def _wrapper(country_name: str) -> str:
        filtered_df = filter_by_country(df, country_name)
        # Convert DataFrame to JSON string if filter_by_country returns a DataFrame object
        if isinstance(filtered_df, pd.DataFrame):
            return filtered_df.to_json(orient="records")
        return str(filtered_df)
    
    yield FunctionInfo.from_fn(
        _wrapper,
        input_schema=FilterByCountryInput,
        description=(
             "Retrieve individual weather station records and raw temperature rows for a specific country "
             "(e.g., 'United States', 'France'). Use this whenever the user asks how many stations a "
             "country has, station locations/IDs, or specific country data rows."
        )
    )