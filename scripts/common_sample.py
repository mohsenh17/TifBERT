import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

from bulkGeneFormer.config.load_config import load_config
from bulkGeneFormer.data import filter_and_save_by_column_match

def main(args=None):
    if args:
        config = load_config(args)
    else:
        config = load_config()


    filter_and_save_by_column_match(
        df1_path=config['paths']['expected_count_qc_filtered_common'],
        df2_path=config['paths']['cancer_type']['cancer_type_raw'],
        output_path=config['paths']['cancer_type']['cancer_type_common_samples'],
    )



if __name__ == "__main__":
    args = sys.argv[1:]
    print("Command line arguments:", args if args else "None")
    main(args[0] if args else None)