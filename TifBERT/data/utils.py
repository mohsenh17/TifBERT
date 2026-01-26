import pandas as pd


def add_numeric_column(tsv_path, column_name, output_path):
    """
    Reads a TSV file, converts a specified column to numeric codes, 
    and saves the result to a new TSV file.
    
    Args:
        tsv_path (str): Path to the input TSV file.
        column_name (str): Name of the column to convert to numeric codes.
        output_path (str): Path to save the updated TSV file.
    """
    # Read the TSV file
    df = pd.read_csv(tsv_path, sep="\t")

    if column_name not in df.columns:
        raise ValueError(f"Column '{column_name}' not found in the TSV file.")

    # Convert column to numeric codes
    df[f"{column_name}_numeric"] = df[column_name].astype('category').cat.codes

    # Save the updated dataframe
    df.to_csv(output_path, sep="\t", index=False)


def show_column_distribution(df_path, column, output_dir):
    """
    Show the count distribution of classes in a given numeric column.
    
    Args:
        df_path (str): Path to the input DataFrame.
        column (str): Name of the numeric column to analyze.
        output_dir (str): Directory to save the distribution plot.
    """
    import matplotlib.pyplot as plt

    df_name = df_path.stem
    df = pd.read_csv(df_path, sep='\t')
    
    if column not in df.columns:
        raise ValueError(f"Column '{column}' not found in DataFrame.")

    value_counts = df[column].value_counts().sort_index()

    # Display counts
    print("Class Counts:")
    print(value_counts)

    # Plot bar chart
    plt.figure(figsize=(8, 5))
    y_max = max(value_counts) * 1.15
    plt.ylim(0, y_max)
    ax = value_counts.plot(kind="bar", color="skyblue", edgecolor="black")

    # Add numbers on top of each bar
    for i, count in enumerate(value_counts):
        ax.text(i, count + max(value_counts)*0.01, str(round(count*100/len(df),1)), ha='center', va='bottom')


    plt.title(f"Class Counts for '{column}'")
    plt.xlabel("Class")
    plt.ylabel("Count")
    plt.grid(axis="y", linestyle="--", alpha=0.7)
    plt.tight_layout()
    filename = f"{output_dir}/{df_name}_{column}_distribution.png"
    plt.savefig(filename)
