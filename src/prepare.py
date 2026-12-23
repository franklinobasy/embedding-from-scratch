"""Split the papers and train a WordPiece tokenizer on the training split only."""
import json, random
from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, trainers

with open("../data/arxiv.jsonl") as f:
    papers = [json.loads(line) for line in f]
random.Random(0).shuffle(papers)
test, train = papers[:1000], papers[1000:]
for name, split in [("train", train), ("test", test)]:
    with open(f"../data/{name}.jsonl", "w") as f:
        f.writelines(json.dumps(p) + "\n" for p in split)

tokenizer = Tokenizer(models.WordPiece(unk_token="[UNK]"))
tokenizer.normalizer = normalizers.BertNormalizer(lowercase=True)
tokenizer.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
trainer = trainers.WordPieceTrainer(vocab_size=16000, special_tokens=["[PAD]", "[UNK]"])
texts = (text for p in train for text in (p["title"], p["abstract"]))
tokenizer.train_from_iterator(texts, trainer=trainer)
tokenizer.save("../data/tokenizer.json")

sample = test[0]["title"]
print(f"train={len(train)} test={len(test)} vocab={tokenizer.get_vocab_size()}")
print("title :", sample)
print("tokens:", tokenizer.encode(sample).tokens)
lengths = sorted(len(tokenizer.encode(p["abstract"]).ids) for p in train)
print(f"abstract tokens: median={lengths[len(lengths)//2]} p95={lengths[int(len(lengths)*0.95)]}")
