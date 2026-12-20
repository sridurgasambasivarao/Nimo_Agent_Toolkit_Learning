import json
import pandas as pd
from typing import Literal, Optional
from pydantic import BaseModel, Field
from nat.builder.builder import Builder
from nat.builder.function_info import FunctionInfo
from nat.cli.register_workflow import register_function
from nat.data_models.function import FunctionBaseConfig
from .stats_tool import load_climate_data, DATA_PATH


def find_extreme_years(df: pd.DataFrame, n: int = 5, extreme_type: str = "warmest") -> str:
    """
    Find the warmest or coldest years globally.
    
    Args:
        df: Temperature data DataFrame  
        n: Number of years to return
        extreme_type: 'warmest' or 'coldest'
        
    Returns:
        JSON string with extreme years
    """
    # Calculate global annual means
    if 'annual_temperature' in df.columns:
        annual_means = df.groupby('year')['annual_temperature'].mean()
    else:
        annual_means = df.groupby('year')['temperature'].mean()
    
    # Sort appropriately
    sorted_years = annual_means.sort_values(ascending=(extreme_type == 'coldest'))
    
    results = []
    for i, (year, temp) in enumerate(sorted_years.head(n).items()):
        results.append({
            "rank": i + 1,
            "year": int(year),
            "temperature": round(float(temp), 2)
        })
    
    return json.dumps({
        "type": extreme_type,
        "years": results
    }, indent=2)

# 1. Empty configuration object (no YAML fields required)
class FindExtremeYearsConfig(FunctionBaseConfig, name="find_extreme_years"):
    pass


# 2. Input schema (arguments the LLM will generate at runtime)
class FindExtremeYearsInput(BaseModel):
    n: int = Field(default=5, description="Number of years to return.")
    extreme_type: Literal["warmest", "coldest"] = Field(
        default="warmest",
        description="Whether to find the 'warmest' or 'coldest' years.",
    )

# 3. Register the tool with NAT
@register_function(config_type=FindExtremeYearsConfig)
async def find_extreme_years_tool(config: FindExtremeYearsConfig, builder: Builder):
    # Load the DataFrame once at startup using your helper and constant
    df = load_climate_data(DATA_PATH)

    async def _wrapper(n: int = 5, extreme_type: str = "warmest") -> str:
        return find_extreme_years(df=df, n=n, extreme_type=extreme_type)

    yield FunctionInfo.from_fn(
        _wrapper,
        input_schema=FindExtremeYearsInput,
        description="Find the warmest or coldest years globally from temperature data.",
    )