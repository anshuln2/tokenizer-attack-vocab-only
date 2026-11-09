# Train tokenizer on a randomly sampled mix of n data categories, saving the output in output_dir.
n=112
test_id=0
output_dir=experiments/mixed_languages/n_${n}/$test_id
corpus_dir=/gscratch/scrubbed/alisaliu/oscar-corpus/processed

echo "Training tokenizers on mixes of $n languages"
python -m train_mixed_tokenizer \
    --output_dir $output_dir \
    --num_categories $n \
    --corpus_dir $corpus_dir

# Small OPUS example using the same byte-based file mixing and byte-level BPE:
# .venv-paper/bin/python train_mixed_tokenizer.py \
#     --corpus_dir experiments/opus100_en_ru/paper_setup/train \
#     --languages en,ru --alpha 0.3 --total_bytes 1000000 \
#     --vocab_size 30000 --seed 0 \
#     --output_dir experiments/opus100_en_ru/paper_setup/runs/example
