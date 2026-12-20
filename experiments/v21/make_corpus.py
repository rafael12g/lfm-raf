"""Original, deterministic bilingual seed corpus. Synthetic skills, not a general benchmark."""
import random,json
from pathlib import Path
def corpus(seed,n,split):
    r=random.Random(seed); out=[]
    def add(q,a,skill):out.append(dict(prompt=q,answer=str(a),skill=skill,split=split))
    for k in range(n):
        en=k%2==0; a,b,c=r.sample(range(21,190) if split=='train' else range(201,399),3)
        kind=k%10
        if kind==0:add(f"What is {a}+{b}-{c}? Answer with the number only." if en else f"Calcule {a}+{b}-{c}. Réponds uniquement par le nombre.",a+b-c,'math')
        elif kind==1:
            d=r.choice([5,10,20,25,50]);add(f"Un prix de {a} euros baisse de {d} %. Quel est le montant de la remise ? Donne uniquement le nombre.",f"{a*d/100:g}",'math')
        elif kind==2:
            x,y=r.randint(2,15),r.randint(2,15)
            add(f"Résous {x}x + {b} = {x*y+b}. Donne x uniquement.",y,'logic')
        elif kind==3:
            words=r.sample(['amber','blue','cloud','delta','echo','fern','green','harbor','ivory','jade','kite','lime','moon','north','opal','pearl','quartz','ruby','stone','tiger','violet','wind'],4)
            add(f"Sort these words alphabetically and output only the comma-separated list: {', '.join(words)}",', '.join(sorted(words)),'instructions')
        elif kind==4:
            vals=r.sample(range(a,a+20),5);add(f"Quel est le résultat de Python : len(set({vals+[vals[0]]})) ? Réponds par un entier.",5,'code')
        elif kind==5:
            vals=r.sample(range(a,a+25),6);add(f"Python: what does sum(x for x in {vals} if x % 2 == 0) return? Integer only.",sum(x for x in vals if x%2==0),'code')
        elif kind==6:
            add(f"Une voiture roule à {a} km/h pendant 30 minutes à vitesse constante. Distance en km, nombre seul ?",f"{a/2:g}",'science')
        elif kind==7:
            add(f"Reply with exactly this string, no quotes or explanation: ref-{a}-{b}-{c}",f"ref-{a}-{b}-{c}",'instructions')
        elif kind==8:
            d=r.randint(2,8);add(f"If all {a} items are distributed equally among {d} boxes, how many items remain? Integer only.",a%d,'logic')
        else:
            add(f"Réécris les nombres suivants dans l’ordre croissant, séparés par des virgules : {a}, {b}, {c}",', '.join(map(str,sorted([a,b,c]))),'instructions')
    return out
FACTS=[
("Pourquoi les saisons existent-elles ?","L'inclinaison de l'axe terrestre fait varier l'angle et la durée de l'ensoleillement au cours de l'année."),
("Quelle différence entre masse et poids ?","La masse mesure la quantité de matière ; le poids est la force gravitationnelle exercée sur elle."),
("Why is the sky blue?","Air molecules scatter shorter visible wavelengths more strongly than longer ones."),
("What is the difference between a virus and a bacterium?","A bacterium is a cellular organism; a virus requires a host cell to replicate."),
("Quelle est la fonction du coeur ?","Il pompe le sang dans les circulations pulmonaire et systémique."),
("What is photosynthesis?","Organisms use light energy to convert carbon dioxide and water into chemical energy, releasing oxygen in oxygenic photosynthesis."),
("Quelle est la différence entre un atome et une molécule ?","Un atome est une unité d'un élément ; une molécule est composée d'atomes liés."),
("Why does ice float on water?","Solid ice has lower density than liquid water."),
("Quelle est la capitale du Canada ?","Ottawa."),
("Who wrote Pride and Prejudice?","Jane Austen."),
("Quelle est la planète la plus proche du Soleil ?","Mercure."),
("Who painted Guernica?","Pablo Picasso."),
("Comment fonctionne un référendum ?","Les électeurs votent directement sur une question ou une proposition soumise au vote."),
("What does a control group do in an experiment?","It provides a comparison baseline to help isolate the effect of the intervention."),
("Quelle différence entre corrélation et causalité ?","Une corrélation est une association statistique ; elle ne suffit pas à démontrer qu'une variable cause l'autre."),
("What is semantic versioning?","A convention using MAJOR.MINOR.PATCH: incompatible changes, backward-compatible features, and backward-compatible fixes."),
("Qu'est-ce qu'une fonction pure ?","Elle renvoie le même résultat pour les mêmes arguments et ne produit pas d'effet de bord."),
("Why use a hash map?","It provides efficient key-based lookup, commonly expected constant time under suitable hashing assumptions."),
("Qu'est-ce que le DNS ?","Il permet notamment de résoudre les noms de domaine en adresses IP grâce à un système distribué."),
("Why does ping not prove HTTPS works?","Ping tests ICMP reachability, not the TCP port, TLS handshake or HTTP application."),
("Quelle différence entre RAID 1 et sauvegarde ?","RAID 1 duplique les données pour la disponibilité ; une sauvegarde indépendante permet de restaurer des versions perdues."),
("What is a transaction in a database?","A unit of work that can be committed or rolled back, subject to the database's transaction guarantees."),
("Écris une fonction Python qui vérifie exclusivement une adresse IPv4.","import ipaddress\n\ndef is_ipv4(s):\n    if not isinstance(s, str):\n        return False\n    try:\n        ipaddress.IPv4Address(s)\n        return True\n    except ValueError:\n        return False"),
("Write a Python function that returns the median of a nonempty list.","from statistics import median\n\ndef get_median(values):\n    return median(values)"),
("Écris une fonction Python qui renvoie les éléments uniques dans leur ordre d'apparition.","def unique(items):\n    return list(dict.fromkeys(items))"),
("What distinguishes a list from a tuple in Python?","A list is mutable; a tuple is immutable as a sequence."),
("Quel est le rôle de Kerberos ?","Il authentifie les identités grâce à des tickets délivrés par un centre de distribution de clés."),
("Why is a backup restore test necessary?","A successful backup job does not prove that the data can be restored completely and within the required time."),
("Si A implique B et A est vrai, que conclure ?","B est vrai (modus ponens)."),
("If all squares are rectangles, are all rectangles squares?","No; a rectangle can have unequal adjacent sides."),
("Traduis en anglais : Je vais au travail.","I am going to work."),
("Translate into French: The door is closed.","La porte est fermée."),
("Quelle est la différence entre une hypothèse et une théorie scientifique ?","Une hypothèse est une proposition testable ; une théorie scientifique est un cadre explicatif étayé par des observations et des tests."),
("What is the purpose of version control?","It records changes and supports comparing, restoring and collaborating on versions of files."),
("Un utilisateur demande un chiffre exact mais les données nécessaires manquent. Que faire ?","Signaler ce qui manque et demander les données, plutôt que d'inventer une valeur."),
("What is a leap year in the Gregorian calendar?","A year divisible by four, except century years not divisible by 400."),
]
EVAL_FACTS=[
("Quelle est la différence entre une éclipse lunaire et une éclipse solaire ?","Une éclipse lunaire survient lorsque la Terre masque la lumière solaire atteignant la Lune ; une éclipse solaire lorsque la Lune masque le Soleil vu depuis la Terre."),
("What is the capital of Australia?","Canberra."),
("Pourquoi un objet tombe-t-il dans le vide ?","La gravitation lui impose une accélération vers la masse qui l'attire."),
("What is a mutex used for?","Mutual exclusion protects a shared resource from concurrent access by multiple threads."),
("Donne la différence entre TCP et UDP.","TCP assure un flux ordonné et fiable par retransmission ; UDP transmet des datagrammes sans garantie de livraison ni d'ordre."),
("Why is a checksum useful?","It helps detect accidental data corruption."),
("Quel est le rôle du noyau d'un système d'exploitation ?","Il gère les ressources matérielles et fournit des mécanismes de gestion des processus, de la mémoire et des entrées-sorties."),
("Who wrote Frankenstein?","Mary Shelley."),
("Quelle est la formule de la vitesse moyenne ?","La distance parcourue divisée par la durée écoulée."),
("Translate into English: La réunion commence demain.","The meeting starts tomorrow."),
]
if __name__=='__main__':
    dest=Path(__file__).parent
    partitions={'train':corpus(19,1000,'train')+[dict(prompt=q,answer=a,skill='knowledge',split='train') for q,a in FACTS],
        'validation':corpus(91,40,'validation')+[dict(prompt=q,answer=a,skill='knowledge',split='validation') for q,a in EVAL_FACTS[:5]],'test':corpus(117,40,'test')+[dict(prompt=q,answer=a,skill='knowledge',split='test') for q,a in EVAL_FACTS[5:]]}
    seen=set()
    for name,rows in partitions.items():
        rows=[x for x in rows if x['prompt'] not in seen and not seen.add(x['prompt'])]
        (dest/(name+'.jsonl')).write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rows),encoding='utf-8')
        print(name,len(rows))
