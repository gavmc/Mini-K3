from tokenizers import Tokenizer, pre_tokenizers, decoders, processors
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from datasets import load_dataset
import numpy as np
import json
from tqdm import tqdm


def batch_iterator(ds, batch_size=1000):
    for batch in ds.iter(batch_size=batch_size):
        yield batch["text"]

def sft_iterator(ds, batch_size=1000):
    for batch in ds.iter(batch_size=batch_size):
        yield batch


def format_response(think, response):
    if think:
        return f"<think>\n{think}\n</think>\n{response}"
    return f"<think>\n</think>\n{response}"

def format_message(query, response):
    return (
        f"<|im_start|>user\n{query}<|im_end|>\n"
        f"<|im_start|>assistant\n{response}<|im_end|>\n"
    )



def train_tokenizer(vocab_size, train_data, path):

    tokenizer = Tokenizer(BPE())

    tokenizer.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Digits(individual_digits=True), pre_tokenizers.ByteLevel(add_prefix_space=False)])
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.post_processor = processors.ByteLevel(trim_offsets=True)

    trainer = BpeTrainer(
        special_tokens=["<|im_start|>", "<|im_end|>", "<|pad|>", "<|endoftext|>", "<think>", "</think>"],
        vocab_size=vocab_size,
        min_frequency=2,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True
    )

    tokenizer.train_from_iterator(train_data, trainer)
    tokenizer.save(path)


def tokenize_dataset(tok_file, files, path):
    fineweb = load_dataset("parquet", data_files=f"data/sample-100M/{files[0]}.parquet", split="train", streaming=True)
    cosmo = load_dataset("parquet", data_files=f"data/sample-100M/{files[1]}.parquet", split="train", streaming=True)
    stack = load_dataset("parquet", data_files=f"data/sample-100M/{files[2]}.parquet", split="train", streaming=True)


    tokenizer = Tokenizer.from_file(tok_file)
    eos_id = tokenizer.token_to_id("<|endoftext|>")

    meta = {"tokens": [0, 0, 0], "tokenizer": tok_file, "EOS": "<|endoftext|>"}

    for i, source in enumerate([fineweb, cosmo, stack]):
        data_text = batch_iterator(source)
        with open(f"{path}/{files[i]}.bin", "wb") as f:
            for texts in data_text:
                enc = tokenizer.encode_batch(texts, add_special_tokens=False)

                for encoding in enc:
                    ids = encoding.ids
                    ids.append(eos_id)

                    tokens = np.asarray(ids, dtype="<u2")
                    meta["tokens"][i] += len(tokens)
                    tokens.tofile(f)

    with open(f"{path}/metadata.json", "w") as f:
        json.dump(meta, f)

def tokenize_sft(tok_file, files, path):
    data = {
        f: load_dataset("parquet", data_files=f"data/sft/{f}.parquet", split="train", streaming=True)
        for f in files
    }

    tokenizer = Tokenizer.from_file(tok_file)

    meta = {
        "examples": [0 for _ in range(len(files))],
        "tokens": [0 for _ in range(len(files))],
        "offsets": [[0] for _ in files],
        "tokenizer": tok_file,
    }

    model_start = tokenizer.encode("<|im_start|>assistant\n").ids
    eos_id = tokenizer.token_to_id("<|im_end|>")
    
    for i, f in enumerate(files):
        with open(f"{path}/{f}.bin", "wb") as file:
            for batch in tqdm(sft_iterator(data[f], batch_size=1000)):
                texts = []

                for system, messages in zip(batch["system"], batch["messages"]):
                    out = "<|endoftext|>"

                    if system:
                        out += f"<|im_start|>system\n{system}<|im_end|>\n"

                    for message in messages:
                        query = message["query"]
                        thinking = message["response"]["thinking"]
                        content = message["response"]["content"]

                        response = format_response(thinking, content)
                        out += format_message(query, response)

                    texts.append(out)

                enc = tokenizer.encode_batch(texts, add_special_tokens=False)

                for encoding in enc:
                    ids = encoding.ids
                    if len(ids) > 2048:
                        continue
                    tokens = np.asarray(ids, dtype="<u2")
                    meta["examples"][i] += 1
                    meta["tokens"][i] += len(tokens)
                    meta["offsets"][i].append(meta["offsets"][i][-1] + len(tokens))
                    tokens.tofile(file)


        

        input_ids = np.memmap(f"{path}/{f}.bin", dtype="<u2", mode="r")

        windows = np.lib.stride_tricks.sliding_window_view(input_ids, len(model_start))
        starts = np.flatnonzero(np.all(windows == model_start, axis=1))
        starts = np.append(starts, len(input_ids))
    
        mask = np.full_like(input_ids, 65535)
        
        for j in tqdm(range(len(starts)-1)):
            offset = np.flatnonzero(input_ids[starts[j]:starts[j+1]] == eos_id)[0]

            start = starts[j] + len(model_start)
            end = starts[j] + offset + 1
            mask[start:end] = input_ids[start:end]

        with open(f"{path}/{f}-tgt.bin", "wb") as file:
            mask.tofile(file)

    with open(f"{path}/metadata.json", "w") as f:
        json.dump(meta, f)

            

                


    
    




if __name__ == "__main__":
    
    #tokenize_dataset("tokenizer/tokenizer-32K.json", ["fineweb-edu", "cosmopedia-v2", "stack-edu-Python"], "data/tokenized/sample-100M")
    files = [
        "smol-smoltalk-train",
        "smoltalk2-SFT-smoltalk_systemchats_Qwen3_32B_think",
        "smoltalk2-SFT-smoltalk_everyday_convs_reasoning_Qwen3_32B_think",
        "OpenThink-hybrid-train",
        "SmallThoughts-train",
        "NuminaMath-TIR-train",
        "OpenMathInstruct-1-train",
        "smoltalk-smol-rewrite-train",
        "smoltalk-smol-summarize-train",
    ]
    tokenize_sft("tokenizer/tokenizer-32K.json", files, "data/tokenized/sft")

    
    