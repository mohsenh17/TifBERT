from typing import Dict, List, Optional, Set, Union
import os
import pandas as pd
from pathlib import Path

def dataset_split_and_save_to_dir(input_path: str, 
                                  test_size: float = 0.1,
                                  val_size: float = 0.1,
                                  random_state: int = 42,
                                  output_dir: str = "splits" 
                                ) -> Dict[str, List[str]]:
    """
    Splits a long text into word chunks, divides them into train/val/test splits,
    and saves each split as a separate tex file in the specified directory.

    Args:
        passage_path_config (Dict): Configuration dictionary containing paths to the input text file and output text files.
        passage_config (Dict): Configuration dictionary containing parameters for chunking and splitting.
    Returns:
        Dict[str, List[str]]: Dictionary containing "train", "val", and "test" splits.
    """
    from sklearn.model_selection import train_test_split
    
    with open(input_path, 'r') as f:
        lines = [line.strip() for line in f if line.strip()]

    train_chunks, valTest_chunks = train_test_split(lines, 
                                                    test_size=(test_size+val_size), 
                                                               random_state=random_state)

    test_ratio = test_size / (test_size + val_size)
    val_chunks, test_chunks = train_test_split(valTest_chunks, test_size=test_ratio, 
                                               random_state=random_state)

    data_splits = {
        "train": train_chunks,
        "val": val_chunks,
        "test": test_chunks
    }

    for name, data in data_splits.items():
        file_path = Path(output_dir) / f"gene_passage_{name}.txt"
        with open(file_path, 'w') as f:
            f.write("\n".join(data))

    return data_splits


def create_100_line_dataset(
    input_path: str,
    output_path: str,
    chunk_size: Optional[int] = 512,
    stride: Optional[int] = 256
):
    """
    Processes the first 100 lines of a file and splits them into overlapping token chunks.

    Args:
        input_path (str): Path to the input file.
        output_path (str): Output path for the dataset with 100 lines.
        chunk_size (int, optional): Number of tokens per chunk. Default is 512.
        stride (int, optional): Stride between chunks. Default is 256.
    """
    with open(input_path, 'r') as f_in, open(output_path, 'w') as f_out:
        for line_count, line in enumerate(f_in):
            if line_count >= 100:
                break
            tokens = line.strip().split()
            for i in range(0, len(tokens), stride):
                chunk = tokens[i:i + chunk_size]
                if chunk:
                    f_out.write(' '.join(chunk) + '\n')


def create_unique_word_dataset(
    input_path: str,
    output_path: str,
    chunk_size: Optional[int] = 512,
    stride: Optional[int] = 256,
    unique_word_threshold: Optional[int] = 4000,
    line_limit: Optional[int] = 1000
):
    """
    Processes a file and splits lines into overlapping token chunks until a
    cumulative unique word threshold is reached.

    Args:
        input_path (str): Path to the input file.
        output_path (str): Output path for the dataset limited by unique words.
        chunk_size (int, optional): Number of tokens per chunk. Default is 512.
        stride (int, optional): Stride between chunks. Default is 256.
        unique_word_threshold (int, optional): Unique word limit. Default is 4000.
        line_limit (int, optional): Maximum number of genes to process in each line. Default is 1000.
    """
    unique_words: Set[str] = set()
    threshold_reached = False

    with open(input_path, 'r') as f_in, open(output_path, 'w') as f_out:
        for line in f_in:
            if threshold_reached:
                break
            tokens = line.strip().split()
            for i in range(0, line_limit, stride):
                chunk = tokens[i:i + min(chunk_size, line_limit)]
                if not chunk:
                    continue
                unique_words.update(chunk)
                f_out.write(' '.join(chunk) + '\n')
                if len(unique_words) >= unique_word_threshold:
                    threshold_reached = True
                    break



def split_file_by_id(input_path: Union[str, Path], output_dir: Union[str, Path]) -> None:
    """
    Splits an input text file into multiple files based on unique IDs before the colon.
    
    args:
        input_path (Union[str, Path]): Path to the input text file.
        output_dir (Union[str, Path]): Directory to save the split files.
    Returns:
        None
    """
    input_path = Path(input_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)

    file_handles = {}

    with input_path.open("r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            sample_id, _ = line.split(":", 1)
            sample_id = sample_id.strip()

            if sample_id not in file_handles:
                file_handles[sample_id] = open(output_dir / f"{sample_id}.txt", "a")

            file_handles[sample_id].write(line + "\n")

    # Close all files
    for fh in file_handles.values():
        fh.close()


def filter_samples(dir_path: str, csv_path: str, output_path: str):
    """
    Filters samples based on files in a directory and keeps at most 10 per disease group.

    Args:
        dir_path (str): Path to directory containing files (one per sample).
        csv_path (str): Path to CSV file with 'sample' and '_primary_disease_numeric' columns.
        output_csv (str, optional): If given, saves the filtered dataframe to this path.

    Returns:
        None
    """
    # 1. List all files (only names without extension)
    file_names = {os.path.splitext(f)[0] for f in os.listdir(dir_path) if os.path.isfile(os.path.join(dir_path, f))}
    
    # 2. Load CSV
    df = pd.read_csv(csv_path, sep='\t')
    
    # 3. Keep rows where sample exists in dir
    df_filtered = df[df['sample'].astype(str).isin(file_names)]
    
    # 4. For each disease group, keep at most 10
    df_limited = (
        df_filtered
        .groupby('_primary_disease_numeric', group_keys=False)
        .apply(lambda g: g.sample(n=min(len(g), 10), random_state=42))
    )
    
    df_limited.to_csv(output_path, index=False, sep='\t')
