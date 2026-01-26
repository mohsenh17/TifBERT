from transformers import BertConfig, BertForMaskedLM

def get_bert_config():
    config = BertConfig()
    config.max_position_embeddings = 2048
    return config

def get_gene_bert_model(config=None):
    if config is None:
        config = get_bert_config()
    return BertForMaskedLM(config)
