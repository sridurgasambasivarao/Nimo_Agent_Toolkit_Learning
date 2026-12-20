import json
import pandas as pd
from pydantic import BaseModel

from nat.builder.builder import Builder
from nat.builder.function_info import FunctionInfo
from nat.cli.register_workflow import register_function
from nat.data_models.function import FunctionBaseConfig

from .stats_tool import load_climate_data, DATA_PATH

def list_countries(df: pd.DataFrame) -> str:
    """
    List all available countries in the dataset.
    
    Args:
        df: Temperature data DataFrame
        
    Returns:
        JSON string with list of countries
    """
    countries = sorted(df['country_name'].unique())
    
    return json.dumps({
        "available_countries": countries,
        "total_count": len(countries)
    }, indent=2)


# 1. Configuration object
class ListCountriesConfig(FunctionBaseConfig, name="list_countries"):
    pass


# 2. Empty input schema (no arguments needed from the LLM)
class ListCountriesInput(BaseModel):
    pass


# 3. Register the tool with NAT
@register_function(config_type=ListCountriesConfig)
async def list_countries_tool(config: ListCountriesConfig, builder: Builder):
    df = load_climate_data(DATA_PATH)

    async def _wrapper(input_data: ListCountriesInput) -> str:
        return list_countries(df=df)

    yield FunctionInfo.from_fn(
        _wrapper,
        input_schema=ListCountriesInput,
        description="List all available countries in the temperature dataset.",
    )
