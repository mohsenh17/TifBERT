import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

from bulkGeneFormer.config.load_config import load_config
from bulkGeneFormer.data import GTEx_replace_ids_with_gene_symbols

def main(args=None):
    if args:
        config = load_config(args)
    else:
        config = load_config()

    base_path = '/home/mohsen/work/yorku/datasets/GTEx/'
    input_pathes = ['part1.tsv', 'part2.tsv', 'part3.tsv', 'part4.tsv']
    output_pathes = ['part1_hugo.tsv', 'part2_hugo.tsv', 'part3_hugo.tsv', 'part4_hugo.tsv']
    #input_path = config['paths'][f'clean_gene_expected_count']
    mapping_path = config['paths']['gene_mapping']
    #output_path = config['paths'][f'expected_count_hugo']
    for input_path, output_path in zip(input_pathes, output_pathes):
        GTEx_replace_ids_with_gene_symbols(
            dataset_path=base_path+input_path,
            mapping_path=mapping_path,
            output_path=base_path+output_path
        )

if __name__ == "__main__":
    args = sys.argv[1:]
    print("Command line arguments:", args if args else "None")
    main(args[0] if args else None)