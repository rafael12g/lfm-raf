"""Reproduce the 24-item V21 forced-choice protocol with other causal LMs."""
import argparse, json, random
from pathlib import Path
import torch, transformers
from transformers import AutoModelForCausalLM, AutoTokenizer
from questions import CASES

REVISIONS = {
    "Qwen/Qwen3-0.6B": "c1899de289a04d12100db370d81485cdf75e47ca",
    "HuggingFaceTB/SmolLM2-360M-Instruct": "a10cc1512eabd3dde888204e902eca88bddb4951",
}

@torch.inference_mode()
def evaluate(repo, location):
    torch.set_num_threads(6)
    revision = REVISIONS[repo]
    if location:
        if (location / 'revision').read_text().strip() != revision:
            raise ValueError('Different model revision')
    tok = AutoTokenizer.from_pretrained(location or repo, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(location or repo, revision=revision,
        dtype=torch.bfloat16, attn_implementation='eager').eval()
    rng = random.Random(44)
    letters = [tok(k, add_special_tokens=False).input_ids for k in 'ABCD']
    if any(len(x) != 1 for x in letters):
        raise ValueError('Expected single-token letters')
    rows = []
    for question, correct, *rest in CASES:
        choices = [correct, *rest[:3]]
        rng.shuffle(choices)
        answer = 'ABCD'[choices.index(correct)]
        prompt = question + '\n' + '\n'.join(f'{k}. {v}' for k,v in zip('ABCD',choices)) + '\nAnswer with the letter only.'
        chat = tok.apply_chat_template([dict(role='user', content=prompt)],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids = tok(chat, add_special_tokens=False, return_tensors='pt').input_ids
        scores = model(input_ids=ids, use_cache=False).logits[0,-1,[x[0] for x in letters]].float()
        if not torch.isfinite(scores).all():
            raise ValueError('Non-finite logits')
        pred = 'ABCD'[int(scores.argmax())]
        rows.append(dict(question=question, domain=rest[3], answer=answer, pred=pred,
            correct=answer==pred, probabilities=torch.softmax(scores,0).tolist()))
    return dict(model=repo, revision=revision, torch=torch.__version__, transformers=transformers.__version__,
                correct=sum(x['correct'] for x in rows), count=len(rows), rows=rows)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('model', choices=list(REVISIONS))
    parser.add_argument('--local', type=Path)
    args = parser.parse_args()
    result = evaluate(args.model, args.local)
    output = Path(__file__).parent / (args.model.split('/')[-1]+'.json')
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
    print(output.name, result['correct'], '/', result['count'])
