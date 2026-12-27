from datasets import Dataset, load_dataset, Features, Value, List
from tqdm import tqdm
from config import SFTConfig, Response, Message, Chat
from pydantic import TypeAdapter


sft_cfg = SFTConfig()

features = Features({
    "system": Value("string"),
    "messages": List({
        "query": Value("string"),
        "response": {
            "thinking": Value("string"),
            "content": Value("string")
        }
    })
})


def save_chats(chats, path):
    if not chats:
        raise ValueError(f"No complete chats for {path}")

    adapter = TypeAdapter(list[Chat])
    ds = Dataset.from_list(adapter.dump_python(chats), features=features, split="train")
    path.parent.mkdir(parents=True, exist_ok=True)
    ds.to_parquet(str(path))
    print(path)


def message_chat(ex):
    system = (ex.get("chat_template_kwargs") or {}).get("custom_instructions") or None
    query = None
    messages = []

    for turn in ex["messages"]:
        role = turn["role"]
        content = turn["content"]

        if role == "system":
            if messages or query is not None:
                return None
            system = content
        elif role == "user":
            if query is not None:
                return None
            query = content
        elif role == "assistant":
            if query is None or not content.strip():
                return None

            thinking = None
            if content.lstrip().startswith("<think>"):
                thought, sep, answer = content.lstrip().partition("</think>")
                if not sep or not answer.strip():
                    return None
                thinking = thought.removeprefix("<think>").strip() or None
                content = answer.strip()

            response = Response(thinking=thinking, content=content)
            messages.append(Message(query=query, response=response))
            query = None
        else:
            return None

    if messages and query is None:
        return Chat(system=system, messages=messages)


def save_messages(data, path):
    chats = []
    for ex in tqdm(data):
        chat = message_chat(ex)
        if chat is not None:
            chats.append(chat)

    print(f"Skipped {len(data) - len(chats)} incomplete conversations")
    save_chats(chats, path)


def smol_smoltalk(data_dir):
    data = load_dataset("HuggingFaceTB/smol-smoltalk", split="train", cache_dir=data_dir / "cache")
    save_messages(data, data_dir / "smol-smoltalk-train.parquet")


def smoltalk_systemchats(data_dir):
    data = load_dataset(
        "parquet",
        data_files="hf://datasets/HuggingFaceTB/smoltalk2/SFT/smoltalk_systemchats_Qwen3_32B_think-*.parquet",
        split="train",
        cache_dir=data_dir / "cache",
    )
    save_messages(data, data_dir / "smoltalk2-SFT-smoltalk_systemchats_Qwen3_32B_think.parquet")


def smoltalk_everyday(data_dir):
    data = load_dataset(
        "parquet",
        data_files="hf://datasets/HuggingFaceTB/smoltalk2/SFT/smoltalk_everyday_convs_reasoning_Qwen3_32B_think-*.parquet",
        split="train",
        cache_dir=data_dir / "cache",
    )
    save_messages(data, data_dir / "smoltalk2-SFT-smoltalk_everyday_convs_reasoning_Qwen3_32B_think.parquet")


def openthink(data_dir):
    data = load_dataset("slmconsortium/OpenThink", name="hybrid", split="train", cache_dir=data_dir / "cache")
    chats = []

    for ex in tqdm(data):
        thinking, sep, answer = ex["trace"].rpartition("Final answer:")
        if not sep:
            thinking = ex["trace"]
            answer = ex["answer"]

        response = Response(thinking=thinking.strip() or None, content=answer.strip())
        message = Message(query=ex["question"], response=response)
        chats.append(Chat(system=None, messages=[message]))

    save_chats(chats, data_dir / "OpenThink-hybrid-train.parquet")


def smallthoughts(data_dir):
    data = load_dataset(
        "parquet",
        data_files="hf://datasets/SmallDoge/SmallThoughts/data/train-*.parquet",
        split="train",
        cache_dir=data_dir / "cache",
    )
    chats = []

    for ex in tqdm(data):
        content = ex["messages"][-1]["content"].strip()
        thinking, sep, answer = content.partition("<|end_of_thought|>")
        if not sep or not thinking.startswith("<|begin_of_thought|>"):
            continue

        thinking = thinking.removeprefix("<|begin_of_thought|>").strip()
        answer = answer.strip().removeprefix("<|begin_of_solution|>")
        answer = answer.removesuffix("<|end_of_solution|>").strip()
        if not answer:
            continue

        response = Response(thinking=thinking or None, content=answer)
        message = Message(query=ex["problem"], response=response)
        chats.append(Chat(system=ex["system_prompt"], messages=[message]))

    print(f"Skipped {len(data) - len(chats)} incomplete conversations")
    save_chats(chats, data_dir / "SmallThoughts-train.parquet")


def numinamath_tir(data_dir):
    data = load_dataset(
        "parquet",
        data_files="hf://datasets/project-numina/NuminaMath-TIR/data/train-*.parquet",
        split="train",
        cache_dir=data_dir / "cache",
    )
    chats = []

    for ex in tqdm(data):
        response = Response(thinking=None, content=ex["solution"])
        message = Message(query=ex["problem"], response=response)
        chats.append(Chat(system=None, messages=[message]))

    save_chats(chats, data_dir / "NuminaMath-TIR-train.parquet")


def openmathinstruct(data_dir):
    data = load_dataset(
        "json",
        data_files="hf://datasets/nvidia/OpenMathInstruct-1/correct_solutions/train.jsonl",
        split="train",
        cache_dir=data_dir / "cache",
    )
    chats = []
    seen = set()

    for ex in tqdm(data):
        query = ex["question"].strip()
        if not ex["is_correct"] or query in seen or not ex["generated_solution"].strip():
            continue

        seen.add(query)
        response = Response(thinking=None, content=ex["generated_solution"])
        message = Message(query=query, response=response)
        chats.append(Chat(system=None, messages=[message]))

    save_chats(chats, data_dir / "OpenMathInstruct-1-train.parquet")


def smol_rewrite(data_dir):
    data = load_dataset(
        "parquet",
        data_files="hf://datasets/HuggingFaceTB/smoltalk/data/smol-rewrite/train-*.parquet",
        split="train",
        cache_dir=data_dir / "cache",
    )
    save_messages(data, data_dir / "smoltalk-smol-rewrite-train.parquet")


def smol_summarize(data_dir):
    data = load_dataset(
        "parquet",
        data_files="hf://datasets/HuggingFaceTB/smoltalk/data/smol-summarize/train-*.parquet",
        split="train",
        cache_dir=data_dir / "cache",
    )
    save_messages(data, data_dir / "smoltalk-smol-summarize-train.parquet")


def custom_extraction(data_dir, path):
    data = load_dataset("json", data_files=str(path), split="train", cache_dir=data_dir / "cache")
    save_messages(data, data_dir / "custom-extraction-train.parquet")


def custom_constraints(data_dir, path):
    data = load_dataset("json", data_files=str(path), split="train", cache_dir=data_dir / "cache")
    save_messages(data, data_dir / "custom-constraints-train.parquet")


if __name__ == "__main__":
    smol_smoltalk(sft_cfg.data_dir)
    #smoltalk_systemchats(sft_cfg.data_dir)
    #smoltalk_everyday(sft_cfg.data_dir)
    #openthink(sft_cfg.data_dir)
    #smallthoughts(sft_cfg.data_dir)
    #numinamath_tir(sft_cfg.data_dir)
    #openmathinstruct(sft_cfg.data_dir)
    #smol_rewrite(sft_cfg.data_dir)
    #smol_summarize(sft_cfg.data_dir)
    
