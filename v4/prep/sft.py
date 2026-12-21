from datasets import Dataset, load_dataset, Features




def get_dataset(source):
    data = load_dataset(
        source[0], 
        source[1],
        split=source[2], 
        streaming=source[3],
    )

    for doc in data:
        