import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

from bulkGeneFormer.config.load_config import load_config
from bulkGeneFormer.data import load_and_align_gene_expression_tensor


def main(args=None):
    import numpy as np
    import torch
    if args:
        config = load_config(args)
    else:
        config = load_config()

    file_paths = [
        config["paths"]["batch_norm_qc_filtered_common"],
        config["paths"]["expected_count_qc_filtered_common"],
        config["paths"]["gene_fpkm_qc_filtered_common"],
        config["paths"]["gene_norm_count_qc_filtered_common"],
        config["paths"]["gene_tpm_qc_filtered_common"],
    ] 
    output_path = config["paths"]["gene_expression_tensor"]  # output .npy file path

    tensor, gene_names, sample_names = load_and_align_gene_expression_tensor(
        file_paths,
        fill_value=0,
        union=False           # or True if you want to keep all genes/samples
    )
    tensor_pt = torch.tensor(tensor)  # if not already torch.Tensor

    # Save with names as metadata
    torch.save({
        'tensor': tensor_pt,
        'gene_names': gene_names,
        'sample_names': sample_names
    }, output_path)


if __name__ == "__main__":
    args = sys.argv[1:]
    print("Command line arguments:", args if args else "None")
    main(args[0] if args else None)