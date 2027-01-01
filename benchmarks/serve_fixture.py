"""Build a tiny scripted Llama checkpoint to test token transport without downloading weights."""
import argparse
from pathlib import Path

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from rai_superbpe import RAISuperBPETokenizer, RAISuperBPETokenizerFast


def build(dest, *, fast=False, name=None):
    tok = (RAISuperBPETokenizerFast if fast else RAISuperBPETokenizer).from_rai(name)
    model = LlamaForCausalLM(LlamaConfig(
        vocab_size=len(tok), hidden_size=128, intermediate_size=256, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=2048,
        bos_token_id=0, eos_token_id=1, pad_token_id=2, tie_word_embeddings=False,
    )).eval()
    # With zero attention and MLP weights, the residual stream copies one
    # basis vector. The output head implements a deterministic transition table.
    # A generation header ends in a newline. A completion probe ends in "Salut".
    chains = [
        [tok.encode("\n")[-1], 11, *tok.encode("Caut."), 12, 7,
         *tok.encode('{"name":"meteo","arguments":{}}'), 8, 4],
        [tok.encode("Salut")[-1], *tok.encode("Bună ziua de la Iași!"), 1],
    ]
    transitions = [(a, b) for chain in chains for a, b in zip(chain, chain[1:])]
    assert len({a for a, _ in transitions}) == len(transitions)
    with torch.no_grad():
        for param in model.parameters():
            param.zero_()
        model.model.norm.weight.fill_(1)
        for i, (src, dst) in enumerate(transitions):
            model.model.embed_tokens.weight[src, i] = 1
            model.lm_head.weight[dst, i] = 1
        for chain in chains:
            actual = model(torch.tensor([chain[:-1]])).logits.argmax(-1)[0].tolist()
            assert actual == chain[1:]
    dest.mkdir(parents=True, exist_ok=False)
    model.half().save_pretrained(dest)
    tok.save_pretrained(dest)
    print(f"Scripted integration fixture only, no learned language capability. Saved to {dest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--fast", action="store_true", help="Use the local fast tokenizer export")
    parser.add_argument("--model", help="Bundled SuperBPE ID, including coverage profiles")
    args = parser.parse_args()
    build(args.destination, fast=args.fast, name=args.model)
