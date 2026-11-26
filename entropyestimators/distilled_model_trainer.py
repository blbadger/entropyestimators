import os
import torch
from einops import rearrange
import transformers
from transformers import AutoTokenizer

from datasets import load_dataset, load_from_disk
import transformers
from transformers import LlamaConfig, LlamaForCausalLM, LlamaModel
from prettytable import PrettyTable
from safetensors.torch import save_file
from safetensors import safe_open
import safetensors
import datasets
import warnings
import shutil
from dotenv import load_dotenv

from transformer_autoencoder import AbbreviatedModel, AutoencodingTransformer, AutoencodingTransformerMod, UnrolledAutoencodingTransformer
from memory_transformer import VariableMemoryTransformer, MemoryTransformer, RecurrentMemoryTransformer, ProjMemoryTransformer

warnings.filterwarnings(action='ignore')

load_dotenv()
checkpoint_root = os.getenv('CHECKPOINT_ROOT')
data_root = os.getenv('DATA_ROOT')

device = 'cuda' if torch.cuda.is_available else 'cpu'

class DistilledModel(torch.nn.Module):
    def __init__(self, model, trained_model):
        super().__init__()
        self.model = model
        self.trained_model = trained_model
        for _, param in self.trained_model.named_params():
            param.requires_grad = False
        self.loss = nn.CrossEntropyLoss
        
    def forward(self, input_ids, labels, attention_mask, attribution, *args, **kwargs):
        with torch.no_grad():
            distilled_logits = self.trained_model(input_ids, attention_mask=attention_mask).logits # shape [b t e]
        distilled_ids = torch.argmax(distilled_logits, dim=-1) # shape [b t]
        output = self.model(distilled_ids)

        shifted_output = model_output[..., :-1]
        shifted_labels = labels[..., 1:]
        loss = self.cel(shifted_output, shifted_labels)
        return loss, model_output


tokenizer = AutoTokenizer.from_pretrained(f"{data_root}/tokenizer_fineweb_8k")
tokenizer.pad_token = tokenizer.eos_token
n_vocab = len(tokenizer)

decoder_dim = 512
context_length = 1024
n_layers = 16
n_heads = 4

vocab_size = 8000
llama_config_kwargs = {
    'hidden_size':decoder_dim,
    'intermediate_size': 4*decoder_dim,
    'num_hidden_layers': n_layers,
    'num_attention_heads': n_heads,
    'vocab_size': vocab_size
}
# Initializing a LLaMA model
configuration = LlamaConfig(**llama_config_kwargs)

model = LlamaForCausalLM(configuration)
trained_model = LlamaForCausalLM(configuration)
model_path = f'{checkpoint_root}/clm_model.safetensors'
load_model(trained_model, model_path)

# Initializing a model from the llama-7b style configuration
model = DistilledModel(model, trained_model)

train_path = f"{data_root}/fineweb-edu-tokenized-train-c1024-8k"
test_path = f"{data_root}/fineweb-edu-tokenized-test-c1024-8k"

train_dataset = load_from_disk(train_path).take(50000) # first 50k samples of fineweb to match loss attr
test_dataset = load_from_disk(test_path)

batch_size = 32
n_devices = 4
# get number of devices (assumes that all visible devices are used for training)
if torch.cuda.is_available():
    n_devices = torch.cuda.device_count()

# descriptive name for output
output_dir = f'{checkpoint_root}/fineweb_distilled_transformer\
_d{decoder_dim}\
_n{n_layers}\
_c{context_length}_b{batch_size}x{n_devices}'

mlflow.end_run()
training_arguments = transformers.TrainingArguments(
	num_train_epochs=3,
	per_device_train_batch_size=batch_size,
	per_device_eval_batch_size=batch_size,
	gradient_accumulation_steps=1,
	warmup_steps=500,
	eval_steps=4000,
	save_steps=8000,
	learning_rate=2e-4, 
	fp16=True,
	bf16=False, 
	eval_strategy='steps',
	output_dir=output_dir,
	optim='adamw_torch',
	overwrite_output_dir=True,
	max_steps=200000,
    report_to='none'
)

trainer = transformers.Trainer(
	model=model,
	train_dataset=train_dataset,
	eval_dataset=test_dataset,
	args=training_arguments,
	data_collator=transformers.DataCollatorForLanguageModeling(tokenizer, mlm=False),
)

print (f"training model, saving to {output_dir}")
# save driver code snapshot in checkpoint dir
code_path = os.path.abspath(__file__)
if not os.path.isdir(output_dir):
	os.mkdir(output_dir)
shutil.copy(code_path, output_dir)

print (f"training begun: saving results in {output_dir}")
model.train()
trainer.train()
