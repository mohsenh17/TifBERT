import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

from bulkGeneFormer.config.load_config import load_config
from bulkGeneFormer.data import create_unique_word_dataset, create_100_line_dataset

def main(unique_conf_path, sample_conf_path):
    # Load configuration
    unique_config = load_config(unique_conf_path)
    sample_config = load_config(sample_conf_path)
    for key in ['train', 'val', 'test']:    
        create_unique_word_dataset(
            input_path=unique_config['paths']['gene_passage'][f'gene_passage_{key}'],
            output_path=unique_config['paths']['gene_passage'][f'gene_passage_{key}_chunked'],
            chunk_size=unique_config['gene_passage']['chunk_size'],
            stride=unique_config['gene_passage']['stride_length'],
            unique_word_threshold=unique_config['gene_passage']['unique_word_threshold'],
            line_limit=unique_config['gene_passage']['line_limit'],
        )
        create_100_line_dataset(
            input_path=sample_config['paths']['gene_passage'][f'gene_passage_{key}'],
            output_path=sample_config['paths']['gene_passage'][f'gene_passage_{key}_chunked'],
            chunk_size=sample_config['gene_passage']['chunk_size'],
            stride=sample_config['gene_passage']['stride_length'],
        )



if __name__ == "__main__":
    unique_conf_path = 'configs/config_small_limited_gene.yaml'
    sample_conf_path = 'configs/config_small_gene.yaml'
    main(unique_conf_path, sample_conf_path)