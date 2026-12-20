"""Small original held-out multiple-choice sanity check. Not a standard public benchmark."""
import argparse,json,random
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from safetensors.torch import load_file
from train_generative import compat
# Each item: question, correct answer, three distractors, domain. No test used for tuning.
CASES=[
("What is the chemical symbol for sodium?","Na","S","N","So","science"),
("Which gas is most abundant in Earth's atmosphere?","Nitrogen","Oxygen","Carbon dioxide","Argon","science"),
("Quelle cellule transporte principalement l'oxygène dans le sang ?","Globule rouge","Neurone","Plaquette","Globule blanc","science"),
("Which process turns a liquid into gas at its surface?","Evaporation","Condensation","Freezing","Deposition","science"),
("Quelle est la capitale de la Nouvelle-Zélande ?","Wellington","Auckland","Christchurch","Sydney","knowledge"),
("Who wrote The Little Prince?","Antoine de Saint-Exupéry","Victor Hugo","Jules Verne","Albert Camus","knowledge"),
("Quel pays est traversé par le fleuve Pô ?","Italie","Espagne","Belgique","Pologne","knowledge"),
("In which century was the printing press with movable metal type developed in Europe?","15th","12th","17th","19th","knowledge"),
("If 7 machines each make 9 parts, how many parts do they make together?","63","56","72","16","math"),
("Quel est le résultat de 3/4 + 1/8 ?","7/8","4/12","1/2","5/8","math"),
("Un carré a un périmètre de 36 cm. Quelle est son aire ?","81 cm²","144 cm²","36 cm²","18 cm²","math"),
("What is the next term: 2, 6, 12, 20, 30?","42","36","40","48","math"),
("Tous les A sont B. Aucun B n'est C. Un A peut-il être C ?","Non","Oui","Seulement parfois","Impossible à déterminer","logic"),
("Alice is older than Bob; Bob is older than Carla. Who is youngest?","Carla","Alice","Bob","Cannot determine","logic"),
("If a light is on exactly when a switch is closed, and the light is off, what follows?","Switch is open","Switch is closed","Light must be faulty","Nothing follows","logic"),
("Le texte dit : « Paul a pris le train malgré la pluie. » Pourquoi sait-on qu'il a pris le train ?","Le texte l'affirme explicitement","Parce qu'il pleut","Parce qu'il conduit","On ne peut pas le savoir","reading"),
("In Python, what is the result of bool([])?","False","True","None","Error","code"),
("En Python, quelle expression construit une liste vide ?","[]","{}","()","None","code"),
("In SQL, which clause filters rows before grouping?","WHERE","HAVING","ORDER BY","SELECT DISTINCT","code"),
("Quelle commande Linux affiche le répertoire courant ?","pwd","ls","cd","cat","code"),
("Choose the grammatically correct sentence.","She has finished the work.","She have finished the work.","She has finish the work.","She finishing the work.","language"),
("Quel est le pluriel correct de « un cheval » ?","Des chevaux","Des chevals","Des cheval","Des chevaus","language"),
("Which word is closest in meaning to 'scarce'?","Rare","Abundant","Cheap","Fast","language"),
("Quelle phrase traduit « I have been waiting for an hour » ?","J'attends depuis une heure.","J'attendrai une heure.","J'ai attendu demain.","Je n'attends jamais.","language"),
]
def main():
 a=argparse.ArgumentParser();a.add_argument('--base',required=True,type=Path);a.add_argument('--checkpoint',required=True,type=Path);a.add_argument('--output',required=True,type=Path);a.add_argument('--threads',type=int,default=6)
 args=a.parse_args();torch.set_num_threads(args.threads);compat()
 tok=AutoTokenizer.from_pretrained(args.base,trust_remote_code=True,local_files_only=True)
 model=AutoModelForCausalLM.from_pretrained(args.base,trust_remote_code=True,local_files_only=True,dtype=torch.bfloat16,attn_implementation='eager').eval()
 model.config.use_cache=False;r=random.Random(44);examples=[]
 for question,correct,*rest in CASES:
  choices=[correct,*rest[:3]];domain=rest[3];r.shuffle(choices);answer='ABCD'[choices.index(correct)]
  prompt=question+'\n'+'\n'.join(f'{k}. {v}' for k,v in zip('ABCD',choices))+'\nAnswer with the letter only.'
  p=tok.apply_chat_template([dict(role='user',content=prompt)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
  ids=tok(p,add_special_tokens=False,return_tensors='pt').input_ids
  letters=[tok(k,add_special_tokens=False).input_ids for k in 'ABCD'];assert all(len(x)==1 for x in letters)
  examples.append((question,domain,answer,ids,[x[0] for x in letters]))
 def evaluate():
  rows=[]
  with torch.no_grad(),torch.autocast('cpu',dtype=torch.bfloat16,cache_enabled=False):
   for q,d,answer,ids,letters in examples:
    n=ids.size(1);assert n<=model.config.sliding_window
    mask=torch.full((n,n),float('-inf'),dtype=torch.bfloat16).triu(1)[None,None]
    h=model.model(input_ids=ids,use_cache=False,attention_mask={'full_attention':mask,'sliding_attention':mask,'conv':None}).last_hidden_state
    scores=model.lm_head(h[:,-1,:])[0,letters].float()
    pred='ABCD'[int(scores.argmax())];rows.append(dict(question=q,domain=d,answer=answer,pred=pred,correct=answer==pred,probabilities=torch.softmax(scores,0).tolist()))
  return dict(correct=sum(x['correct'] for x in rows),count=len(rows),rows=rows)
 before=evaluate();print('baseline',before['correct'],before['count'],flush=True)
 state=load_file(args.checkpoint); named=dict(model.named_parameters());assert state and all(name in named and x.shape==named[name].shape for name,x in state.items())
 missing,unexpected=model.load_state_dict(state,strict=False);assert not unexpected and not (set(state)&set(missing))
 after=evaluate();print('candidate',after['correct'],after['count'],flush=True)
 args.output.write_text(json.dumps(dict(baseline=before,candidate=after,method='Constrained next-token choice among A/B/C/D; not free-response generation.'),ensure_ascii=False,indent=2),encoding='utf-8')
if __name__=='__main__':main()
