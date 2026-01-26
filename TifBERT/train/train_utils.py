from transformers import DataCollatorForLanguageModeling, Trainer, TrainingArguments

def get_data_collator(tokenizer, mlm_probability=0.15):
    return DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=True,
        mlm_probability=mlm_probability
    )

def get_training_args(output_dir, batch_size=110, num_epochs=2):
    return TrainingArguments(
        output_dir=output_dir,
        overwrite_output_dir=True,
        num_train_epochs=num_epochs,
        save_steps=10_000,
        save_total_limit=2,
        prediction_loss_only=True,
        per_device_train_batch_size=batch_size
    )

def get_trainer(model, training_args, data_collator, train_dataset, eval_dataset=None):
    return Trainer(
        model=model,
        args=training_args,
        data_collator=data_collator,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset
    )