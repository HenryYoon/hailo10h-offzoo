"""Compare a family's plain-torch reference with Hugging Face on one prompt.
usage: python tests/check_ref.py <family> <model_dir>"""
import sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from hailo10h_offzoo.models import reference

family, d = sys.argv[1], sys.argv[2]
R = reference(family, d); tok = AutoTokenizer.from_pretrained(d); m = AutoModelForCausalLM.from_pretrained(d, torch_dtype=torch.float32)
text = "Once upon a time, there was a little girl named Lily. She loved to play outside with her"
ids = tok(text)["input_ids"]
with torch.no_grad():
    want = m(torch.tensor([ids])).logits[0, -1]
got = R.logits(R.run(ids)[1][-1])
print(family, "tokens", len(ids), "cos", round(float(torch.nn.functional.cosine_similarity(got, want, dim=0)), 7),
      "argmax", int(got.argmax()), int(want.argmax()), repr(tok.decode([int(want.argmax())])))
