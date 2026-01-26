import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

from model.gene_bert import get_gene_bert_model
from model.dataset import GeneBERTDataset
from train.train_utils import get_data_collator, get_training_args, get_trainer
from config.load_config import load_config
from transformers import DataCollatorForLanguageModeling, Trainer, TrainingArguments


def main(args = None):
    if args:
        config = load_config(args)
    else:
        config = load_config()
    
    # Paths
    tokenizer_path = config['paths']['bert_tokenizer']
    train_path = config['paths']['gene_passage']['gene_passage_train_chunked']
    val_path = config['paths']['gene_passage']['gene_passage_val_chunked']

    output_model_path = config['training']['final_model_dir']
    output_dir = config['training']['checkpoint_dir'] 
    mlm_probability = config['training']['mlm_probability']
    batch_size = config['training']['batch_size']
    num_epochs = config['training']['num_epochs']
    max_length = config['training']['max_length']



    # Dataset
    dataset_builder = GeneBERTDataset(tokenizer_path, train_path, 
                                      val_path, max_length=max_length)
    train_ds, val_ds = dataset_builder.get_datasets()
    tokenizer = dataset_builder.get_tokenizer()

    # Model and training setup
    model = get_gene_bert_model()
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=True,
        mlm_probability=mlm_probability
    )
    training_args = TrainingArguments(
        disable_tqdm=True,
        output_dir=output_dir,
        max_grad_norm=0.5,
        overwrite_output_dir=True,
        num_train_epochs=num_epochs,
        eval_strategy="epoch",   
        save_strategy="epoch",         
        logging_strategy="epoch",
        load_best_model_at_end=True,      
        metric_for_best_model="eval_loss",     
        greater_is_better=False,                 
        save_total_limit=1,
        prediction_loss_only=True,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=2e-5,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        data_collator=data_collator,
        train_dataset=train_ds,
        eval_dataset=val_ds
    )

    # Train and save
    #trainer.train(resume_from_checkpoint=True)
    trainer.train()
    trainer.save_model(output_model_path)

if __name__ == "__main__":
    import socket
    print("My hostname:", socket.gethostname())
    print("My IP:", socket.gethostbyname(socket.gethostname()))
    args = sys.argv[1:]
    print("Command line arguments:", args if args else "None")
    main(args[0] if args else None)
