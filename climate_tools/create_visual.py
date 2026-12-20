from typing import Literal, Optional
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from nat.builder.builder import Builder
from nat.builder.function_info import FunctionInfo
from nat.cli.register_workflow import register_function
from nat.data_models.function import FunctionBaseConfig
from .stats_tool import load_climate_data, DATA_PATH
import matplotlib.pyplot as plt

def create_visualization(df: pd.DataFrame, 
                        plot_type: str = "annual_trend",
                        country: Optional[str] = None,
                        save_path: str = "climate_plot.png") -> str:
    """
    Create climate data visualizations and save to file.
    
    Args:
        df: Temperature data DataFrame
        plot_type: Type of plot ('annual_trend', 'country_comparison', 'monthly_pattern')
        country: Optional country to focus on
        save_path: Path to save the plot
        
    Returns:
        Description of what was plotted
    """
    plt.figure(figsize=(10, 6))
    
    # Filter by country if specified
    if country and 'country_name' in df.columns:
        df = df[df['country_name'] == country]
        if df.empty:
            return f"No data found for country: {country}"
    
    if plot_type == "annual_trend":
        # Calculate global annual means
        if 'annual_temperature' in df.columns:
            annual_means = df.groupby('year')['annual_temperature'].mean()
        else:
            annual_means = df.groupby('year')['temperature'].mean()
        
        plt.plot(annual_means.index, annual_means.values, 'b-', linewidth=2)
        plt.scatter(annual_means.index, annual_means.values, alpha=0.6)
        
        # Add trend line
        z = np.polyfit(annual_means.index, annual_means.values, 1)
        p = np.poly1d(z)
        plt.plot(annual_means.index, p(annual_means.index), "r--", alpha=0.8, 
                label=f'Trend: {z[0]*10:.3f}°C/decade')
        
        plt.xlabel('Year')
        plt.ylabel('Temperature (°C)')
        title = f'Annual Average Temperature Trend'
        if country:
            title += f' - {country}'
        plt.title(title)
        plt.legend()
        plt.grid(True, alpha=0.3)
        
    elif plot_type == "country_comparison" and 'country_name' in df.columns:
        # Compare top 5 countries by temperature change
        country_trends = {}
        for country_name in df['country_name'].unique():
            country_data = df[df['country_name'] == country_name]
            if 'annual_temperature' in df.columns:
                yearly = country_data.groupby('year')['annual_temperature'].mean()
            else:
                yearly = country_data.groupby('year')['temperature'].mean()
            
            if len(yearly) > 10:  # Need enough data for trend
                z = np.polyfit(yearly.index, yearly.values, 1)
                country_trends[country_name] = z[0] * 10  # Per decade
        
        # Sort by trend and plot top 5
        sorted_countries = sorted(country_trends.items(), key=lambda x: x[1], reverse=True)[:5]
        
        countries = [c[0] for c in sorted_countries]
        trends = [c[1] for c in sorted_countries]
        
        plt.bar(countries, trends, color='coral', edgecolor='darkred')
        plt.xlabel('Country')
        plt.ylabel('Temperature Trend (°C/decade)')
        plt.title('Top 5 Countries by Warming Trend')
        plt.xticks(rotation=45, ha='right')
        plt.grid(True, alpha=0.3, axis='y')
        
    elif plot_type == "monthly_pattern" and 'month' in df.columns:
        # Monthly temperature pattern
        monthly_means = df.groupby('month')['temperature'].mean()
        
        plt.bar(monthly_means.index, monthly_means.values, color='skyblue', edgecolor='navy')
        plt.xlabel('Month')
        plt.ylabel('Average Temperature (°C)')
        title = 'Monthly Temperature Pattern'
        if country:
            title += f' - {country}'
        plt.title(title)
        plt.xticks(range(1, 13), ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 
                                  'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'])
        plt.grid(True, alpha=0.3)
    
    else:
        plt.close()
        return f"Plot type '{plot_type}' not available for this data"
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    return f"Created {plot_type} plot and saved to {save_path}"

# 1. Tool Configuration (you can still override DATA_PATH in config.yml if desired)
class CreateVisualizationConfig(FunctionBaseConfig, name="create_visualization"):
    data_path: str = Field(
        default=DATA_PATH,
        description="Path to the temperature dataset."
    )
    output_dir: str = Field(
        default=".",
        description="Directory where generated plots will be saved."
    )


# 2. Simplified LLM Input Schema (no data_path needed from the LLM)
class VisualizationInput(BaseModel):
    plot_type: Literal["annual_trend", "country_comparison", "monthly_pattern"] = Field(
        default="annual_trend",
        description="Type of plot ('annual_trend', 'country_comparison', 'monthly_pattern')."
    )
    country: Optional[str] = Field(
        default=None,
        description="Optional country name to filter or focus the plot on."
    )
    save_path: str = Field(
        default="climate_plot.png",
        description="Filename or path to save the output plot."
    )

# 4. Register the Function with NAT
@register_function(config_type=CreateVisualizationConfig)
async def create_visualization_tool(config: CreateVisualizationConfig, builder: Builder):
    
    async def _wrapper(tool_input: VisualizationInput) -> str:
        # Load data using your custom loader
        df = load_climate_data(config.data_path)
        
        full_save_path = f"{config.output_dir.rstrip('/')}/{tool_input.save_path}"
        
        return create_visualization(
            df=df,
            plot_type=tool_input.plot_type,
            country=tool_input.country,
            save_path=full_save_path
        )

    yield FunctionInfo.from_fn(
        _wrapper,
        input_schema=VisualizationInput,
        description="Create climate data visualizations and save them to a file."
    )