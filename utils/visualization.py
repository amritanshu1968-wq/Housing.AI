import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np

def get_theme_colors(theme):
    """
    Returns a dictionary of colors and Plotly templates based on the chosen theme.
    """
    if theme == "light":
        return {
            "template": "plotly_white",
            "gridcolor": "#e2e8f0",
            "titlecolor": "#0f172a",
            "primary": "#2563eb",     # Slate Blue
            "secondary": "#d97706",   # Dark Amber
            "accent": "#db2777",      # Pink
            "bg": "rgba(255,255,255,0)"
        }
    else:
        return {
            "template": "plotly_dark",
            "gridcolor": "#334155",
            "titlecolor": "#f8fafc",
            "primary": "#3b82f6",     # Light Blue
            "secondary": "#f59e0b",   # Amber
            "accent": "#ec4899",      # Pink
            "bg": "rgba(0,0,0,0)"
        }

def plot_target_distribution(df, theme="dark"):
    """
    Plots the distribution of the target variable median_house_value.
    """
    colors = get_theme_colors(theme)
    fig = px.histogram(
        df, 
        x="median_house_value", 
        nbins=50,
        title="Target Distribution: Median House Value",
        labels={"median_house_value": "Median House Value ($)"},
        color_discrete_sequence=[colors["primary"]],
        template=colors["template"]
    )
    fig.update_layout(
        bargap=0.05,
        plot_bgcolor=colors["bg"],
        paper_bgcolor=colors["bg"],
        title_font=dict(size=18, color=colors["titlecolor"]),
        xaxis=dict(gridcolor=colors["gridcolor"]),
        yaxis=dict(gridcolor=colors["gridcolor"])
    )
    return fig

def plot_median_income_vs_price(df, theme="dark"):
    """
    Scatter plot: Median Income vs Median House Value.
    """
    colors = get_theme_colors(theme)
    fig = px.scatter(
        df,
        x="median_income",
        y="median_house_value",
        opacity=0.5,
        title="Median Income vs. Median House Value",
        labels={"median_income": "Median Income (tens of thousands)", "median_house_value": "Median House Value ($)"},
        color="median_house_value",
        color_continuous_scale="Viridis" if theme == "dark" else "Plasma",
        template=colors["template"]
    )
    fig.update_layout(
        plot_bgcolor=colors["bg"],
        paper_bgcolor=colors["bg"],
        title_font=dict(size=18, color=colors["titlecolor"]),
        xaxis=dict(gridcolor=colors["gridcolor"]),
        yaxis=dict(gridcolor=colors["gridcolor"])
    )
    return fig

def plot_geographic_scatter(df, theme="dark"):
    """
    Geographic scatter plot: Latitude vs Longitude.
    Colored by price, sized by population.
    """
    colors = get_theme_colors(theme)
    fig = px.scatter(
        df,
        x="longitude",
        y="latitude",
        color="median_house_value",
        size="population",
        size_max=30,
        opacity=0.4,
        title="Geographical House Prices (Latitude vs. Longitude)",
        labels={
            "longitude": "Longitude",
            "latitude": "Latitude",
            "median_house_value": "House Value ($)",
            "population": "Population"
        },
        color_continuous_scale="Jet",
        template=colors["template"]
    )
    fig.update_layout(
        plot_bgcolor=colors["bg"],
        paper_bgcolor=colors["bg"],
        title_font=dict(size=18, color=colors["titlecolor"]),
        xaxis=dict(gridcolor=colors["gridcolor"]),
        yaxis=dict(gridcolor=colors["gridcolor"])
    )
    return fig

def plot_correlation_heatmap(df, theme="dark"):
    """
    Correlation heatmap of numerical features.
    """
    colors = get_theme_colors(theme)
    num_df = df.select_dtypes(include=[np.number])
    corr_matrix = num_df.corr()
    
    fig = px.imshow(
        corr_matrix,
        text_auto=".2f",
        aspect="auto",
        title="Correlation Heatmap of Numerical Features",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        template=colors["template"]
    )
    fig.update_layout(
        plot_bgcolor=colors["bg"],
        paper_bgcolor=colors["bg"],
        title_font=dict(size=18, color=colors["titlecolor"])
    )
    return fig

def plot_ocean_proximity_count(df, theme="dark"):
    """
    Bar chart: count of records for each ocean proximity category.
    """
    colors = get_theme_colors(theme)
    counts = df["ocean_proximity"].value_counts().reset_index()
    counts.columns = ["Ocean Proximity", "Count"]
    
    fig = px.bar(
        counts,
        x="Ocean Proximity",
        y="Count",
        title="House Counts by Ocean Proximity",
        color="Ocean Proximity",
        color_discrete_sequence=px.colors.qualitative.Safe if theme == "dark" else px.colors.qualitative.Pastel,
        template=colors["template"]
    )
    fig.update_layout(
        plot_bgcolor=colors["bg"],
        paper_bgcolor=colors["bg"],
        title_font=dict(size=18, color=colors["titlecolor"]),
        xaxis=dict(gridcolor=colors["gridcolor"]),
        yaxis=dict(gridcolor=colors["gridcolor"]),
        showlegend=False
    )
    return fig

def plot_distribution_histogram(df, column, bins=30, theme="dark"):
    """
    Generic distribution plot (histogram).
    """
    colors = get_theme_colors(theme)
    clean_col_name = column.replace("_", " ").title()
    fig = px.histogram(
        df,
        x=column,
        nbins=bins,
        title=f"Distribution of {clean_col_name}",
        labels={column: clean_col_name},
        color_discrete_sequence=[colors["primary"]],
        template=colors["template"]
    )
    fig.update_layout(
        bargap=0.05,
        plot_bgcolor=colors["bg"],
        paper_bgcolor=colors["bg"],
        title_font=dict(size=18, color=colors["titlecolor"]),
        xaxis=dict(gridcolor=colors["gridcolor"]),
        yaxis=dict(gridcolor=colors["gridcolor"])
    )
    return fig

def plot_box_plot(df, column, theme="dark"):
    """
    Generic box plot.
    """
    colors = get_theme_colors(theme)
    clean_col_name = column.replace("_", " ").title()
    fig = px.box(
        df,
        y=column,
        title=f"Box Plot of {clean_col_name}",
        labels={column: clean_col_name},
        color_discrete_sequence=[colors["secondary"]],
        template=colors["template"]
    )
    fig.update_layout(
        plot_bgcolor=colors["bg"],
        paper_bgcolor=colors["bg"],
        title_font=dict(size=18, color=colors["titlecolor"]),
        yaxis=dict(gridcolor=colors["gridcolor"])
    )
    return fig

def plot_pair_plot(df, selected_columns, theme="dark"):
    """
    Pair plot using scatter matrix.
    """
    colors = get_theme_colors(theme)
    fig = px.scatter_matrix(
        df,
        dimensions=selected_columns,
        color="median_house_value",
        color_continuous_scale="Viridis" if theme == "dark" else "Plasma",
        title="Pair Plot Matrix of Selected Features",
        template=colors["template"]
    )
    fig.update_layout(
        plot_bgcolor=colors["bg"],
        paper_bgcolor=colors["bg"],
        title_font=dict(size=18, color=colors["titlecolor"])
    )
    fig.update_traces(diagonal_visible=False, showupperhalf=False)
    return fig

def plot_scatter(df, x_col, y_col, theme="dark"):
    """
    Generic interactive scatter plot.
    """
    colors = get_theme_colors(theme)
    clean_x = x_col.replace("_", " ").title()
    clean_y = y_col.replace("_", " ").title()
    fig = px.scatter(
        df,
        x=x_col,
        y=y_col,
        opacity=0.6,
        title=f"{clean_y} vs. {clean_x}",
        labels={x_col: clean_x, y_col: clean_y},
        color="median_house_value" if "median_house_value" in df.columns else None,
        color_continuous_scale="Plasma",
        template=colors["template"]
    )
    fig.update_layout(
        plot_bgcolor=colors["bg"],
        paper_bgcolor=colors["bg"],
        title_font=dict(size=18, color=colors["titlecolor"]),
        xaxis=dict(gridcolor=colors["gridcolor"]),
        yaxis=dict(gridcolor=colors["gridcolor"])
    )
    return fig
