# LFM-RAF — HELIOS V20 | Sparse Mixture of Experts

A high-speed local AI orchestration project for Ollama. HELIOS adds a trained sparse top-1 auxiliary mixture of experts to select relevant knowledge for LFM3. It does **not** modify the generative model weights. 141.84M adjustable parameters across four expert branches; 35.46M adjustable parameters per selected branch. Retrieval accuracy: 99/126 vs 84/126 for ORION on project-specific tests; this is not a general LLM benchmark.

**Source checkout:** pretrained INT8 ONNX weights, tokenizer and prototypes are separate runtime artifacts, not included in this Git tree. Until the release assets are available, use the full V20 archive supplied to the project owner. The lexical and lightweight router fallback works without these files; the full neural benchmark requires them.

The upstream DistilCamemBERT base is attributed in `training/BASE_MODEL_NOTICE.md`. LFM3 weights are not redistributed here. Generation speed requires local benchmark verification.


HELIOS reprend ASTRA V19, ses outils métiers et le modèle génératif Ollama. Nouveau : quatre experts neuronaux spécialisés dans la sélection des fiches de connaissances, avec un routeur léger entraîné. Ce MoE est **auxiliaire**, pas une modification interne du LFM3. LFM3 et ses réglages d'origine restent inchangés.

## Architecture et entraînement

- Quatre branches de DistilCamemBERT initialisées depuis ORION V18. Chacune possède **35 460 121 paramètres ajustables** (cinq blocs Transformer + tête). Les embeddings et le premier bloc sont gelés et communs conceptuellement; les exports ONNX autonomes dupliquent ces poids gelés sur disque.
- **141 840 484 paramètres ajustés**, soit 106 380 363 paramètres ajustables de plus que V18. Vérification réelle des gradients et des valeurs modifiées.
- Top-1 sparse : seul un expert ou l'ancien encodeur ORION est lancé sur une question sans ancrage lexical, jamais les quatre. Le routeur logistique de 16 388 paramètres choisit le domaine. Quand sa confiance est insuffisante, ORION sert de branche de secours. Une abstention d'expert n'entraîne pas un second appel neuronal.
- Quatre experts : réseau (IPv4, routage, DHCP, VLAN, NAT, TCP…), systèmes (Linux, stockage, SSH, Docker, Proxmox), entreprise (DNS, AD, GPO, NTFS, sauvegardes, supervision), développement (Python, Git, HTTP, IA et hors sujet).
- Deux étapes de deux époques chacune, 464 puis 539 exemples d'entraînement distincts, avec des exemples de replay inter-domaines. 51 exemples de validation. Les 52 + 16 + 28 + 30 questions de test sont distinctes des données utilisées pour l'optimisation (aucun texte identique). Les jeux antérieurs sont des tests de régression; les 30 nouvelles questions ont été préparées pendant le second entraînement.
- Le seuil de confiance de la porte et celui de l'expert sont sélectionnés exclusivement sur validation, en pénalisant une mauvaise fiche.
- Les poids des quatre experts sont quantifiés INT8 ONNX et s'exécutent sur CPU. Les réponses LFM3, le débit GPU, la VRAM et le gain de qualité générative global sont à mesurer sur le PC cible; aucun GPU de développement.
- `--no-moe` revient à ORION; `--no-deep-router` revient à NOVA; `--no-learned-router` ne garde que la recherche lexicale. `--warm-moe` précharge les quatre sessions CPU et évite le coût de chargement lors des premières questions, au prix d'une consommation RAM plus élevée.

## Résultats mesurés

141 838 406 valeurs effectivement modifiées par rapport à ORION (141 840 484 valeurs avec gradient non nul). Entraînement CPU : 214,11 s pour les deux phases, quatre époques par branche. Exactitude de validation avec expert approprié connu : 42/51 avant, 48/51 après (ce n'est pas le routeur réel).

| Questions hors entraînement | ORION V18 | HELIOS V20 | Mauvaises fiches ORION / HELIOS |
|---|---:|---:|---:|
| Test hérité | 34/52 | 42/52 | 3 / 4 |
| Cas terrain | 10/16 | 11/16 | 1 / 1 |
| Reformulations | 23/28 | 26/28 | 1 / 1 |
| Nouveau test | 17/30 | 20/30 | 1 / 1 |
| Total (benchmark application) | 84/126 | 99/126 | 6 / 7 |

Ces résultats portent sur la récupération de la bonne fiche (ou l'abstention correcte hors sujet), pas l'exactitude de la réponse LFM3. Le rapport d'export simule la calibration sur des scores pré-calculés et diffère légèrement du benchmark du chemin applicatif réel (97/126 au lieu de 99/126). Les tests hérités ont servi à constater les limites du premier passage, pas à sélectionner les seuils finaux. Le nouveau test de 30 questions n'a pas servi à l'entraînement.

Latence médiane de récupération neuronale ou équivalente, modèles préchargés, CPU de développement : 14,23 / 20,61 / 26,66 / 22,16 ms sur les quatre groupes, contre 13,48 / 20,86 / 25,61 / 23,11 ms pour ORION. Le chargement initial et la génération Ollama ne sont pas inclus.

37 tests automatisés réussis. LFM3 inchangé; aucune preuve d'augmentation des tokens/s ou de la qualité générale de réponse sur GTX 1660 Ti sans test sur la machine cible.

## Tests et reproduction

```powershell
.\.venv\Scripts\python.exe free.py --self-test
.\.venv\Scripts\python.exe benchmark_moe.py
.\.venv\Scripts\python.exe free.py --warm-moe
```

Le benchmark ne requiert pas Ollama. Les temps sont des temps de récupération de fiches, pas des tokens générés par seconde. Les garde-fous et modules experts ASTRA V19 restent disponibles. Les tests de commandes restent des contrôles de syntaxe/contrats, pas une exécution réelle sur Windows.

### Reproduire les deux phases de fine-tuning

Dans un environnement d'entraînement Python contenant PyTorch CPU, Transformers 4.57.1, ONNX Runtime, NumPy et scikit-learn, télécharger les fichiers du modèle de base à [cette révision](https://huggingface.co/cmarkea/distilcamembert-base/tree/82fb7671777bb680416031dcced25c7bfa6e859b). Utiliser le checkpoint ORION V18 livré précédemment. Aucun téléchargement automatique au lancement normal.

```text
python train_moe.py --base BASE_DIR --init ORION-V18-trainable.safetensors --legacy-corpus --output training/moe_round1 --epochs 2 --threads 4 --batch 16 --max-len 40
python train_moe.py --base BASE_DIR --init ORION-V18-trainable.safetensors --resume-dir training/moe_round1 --epochs 2 --threads 4 --batch 16 --max-len 40 --lr 1.5e-5
python export_moe.py --base BASE_DIR
```

Le premier passage utilise les 464 lignes ORION, le second ajoute 75 exemples. Le ZIP runtime contient les modèles INT8, les rapports, les scripts et le corpus. Le checkpoint FP16 optionnel contient les cinq blocs et la tête de chaque expert, utilisables pour reprendre l'entraînement; il est arrondi par rapport au checkpoint FP32 évalué. Voir training/moe et training/moe_round1 pour les métriques et historiques des deux phases.

## Démarrage Windows

Extrais le ZIP puis ouvre le dossier FREE-HELIOS. Lancer `Installer-Encodeur.cmd` une fois : il crée un environnement Python local .venv, installe ONNX Runtime CPU et tokenizers, puis exécute les tests. Lancer ensuite `Lancer-HELIOS.cmd`.

Depuis PowerShell dans FREE-HELIOS :
```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install onnxruntime tokenizers
.\.venv\Scripts\python.exe free.py --self-test
.\.venv\Scripts\python.exe free.py --show-thinking
```

- `/router` affiche l'état de l'encodeur et les paramètres entraînés.
- `--no-deep-router` rétablit NOVA V17 ; `--no-learned-router` garde uniquement la recherche lexicale V16.
- Le programme fonctionne sans dépendances optionnelles via `py -3 free.py --no-deep-router`, mais désactive alors les nouveautés neuronales.
- Si le modèle Ollama local a un autre nom : `--model lfm3:1.7b-qad-q4_0` ou un nom affiché par `ollama list`.
- `ollama ps` dans une seconde fenêtre contrôle le placement du modèle génératif.

## Historique : entraînement réel d’ORION V18

DistilCamemBERT français (cmarkea/distilcamembert-base, révision épinglée et notice dans training/) : 67 524 889 paramètres totaux avec tête de classification, dont **35 460 121 paramètres optimisés** par rétropropagation AdamW. Les embeddings et le premier bloc restent gelés, les cinq derniers blocs et la tête sont entraînés. 464 exemples d'entraînement, 51 de validation, 52 de test ; aucun texte strictement identique entre les partitions. 25 classes (24 sujets techniques + hors sujet). L'encodeur ne génère pas de texte : il sélectionne les fiches contextuelles utiles au LFM3, et peut s'abstenir. Il est exporté en ONNX INT8 pour tourner sur CPU sans dépendre de CUDA. Le routeur lexical historique garde la priorité ; le modèle NOVA appris reste disponible comme secours.

Les rapports détaillés `training/encoder/train_report.json` et `training/encoder/eval_report.json` contiennent les mesures et la sélection du checkpoint. Voir également training/README.md. Les données sont un petit corpus français synthétique spécialisé en infrastructure ; les métriques évaluent la récupération de fiches, pas l'intelligence générale ou la qualité finale des réponses. Les tests de V17 sur le LFM3 CPU sont conservés comme historique, et non attribués à V18.

Sur CPU, 582.4 s d'entraînement, 3 époques/117 mises à jour AdamW. 35,460,047 valeurs distinctes effectivement modifiées par rapport à l'initialisation, 35,460,121 paramètres avec gradient non nul dans les trois premiers lots. Validation de classification FP32 par époque : 31,4 %, 74,5 %, 82,4 %. Le troisième checkpoint a été sélectionné.

| Mesure (52 paraphrases de test) | Lexical V16 | NOVA V17 | ORION V18 |
|---|---:|---:|---:|
| Routages corrects | 5 | 14 | 34 |
| Routages erronés | 1 | 2 | 3 |
| Sujet pertinent sans fiche | 46 | 36 | 15 |

L'encodeur quantifié seul atteint 45/52 en classification top-1 ; le système hybride s'abstient plus souvent par prudence. Sur 16 questions additionnelles, 8/16 (NOVA) contre 10/16 (ORION), une sélection erronée dans les deux cas. Trois erreurs restantes sur le test : disque confondu avec route, droits Linux avec NTFS, conteneur système de virtualisation avec Docker. Aucune garantie de fiabilité universelle.

Le poids ONNX INT8 fait 65.0 Mio, temps médian d'inférence CPU mesuré 15.7 ms (sans tokenisation), parcours de fallback complet 28.4 ms sur le CPU de développement (médiane des questions sans ancrage lexical, y compris les réponses du petit routeur). Temps réel sur ton PC à mesurer. Les 23 tests unitaires V16/V17/V18 ainsi que le self-test historique (80 allocations VLSM, etc.) passent avec l'encodeur actif. La version sans dépendances optionnelles passe ses tests de fallback, avec deux tests ONNX ignorés.

Pour reproduire les 52 tests :
```powershell
.\.venv\Scripts\python.exe benchmark_encoder.py
```
Le checkpoint partiel FP32 ORION-V18-trainable.safetensors a été livré séparément avec V18 pour poursuivre l'entraînement ; le ZIP de lancement contient les poids ONNX nécessaires à l'inférence. SHA-256 du checkpoint : `5212d07abeeb76f7cad139338f77e1f32f13ca6dcdaac1998de4c0437d30a30e`.

## Fonctionnalités héritées de TITAN

- **TURBO adaptatif** : génération directe pour questions de diagnostic et sujets techniques couverts par les fiches; thinking court sur certaines requêtes d'analyse. Budget direct 1024 tokens par défaut (contexte 4096), une reprise ciblée de 1400 tokens maximum. Pas d'objectif de débit garanti.
- **BOOST** : thinking, jusqu'à deux reprises, mêmes contrôles et experts.
- **FREE** : un seul appel direct sans fiches ni reprise automatique. Les contrôles sont rapportés, le texte du modèle n'est pas réécrit.
- **Contrats ciblés** : blocage des faux positifs connus (commandes inventées, paramètres PowerShell, adresses absentes, erreurs DNS/AD, RAID, Docker). Les règles sont partielles; une commande absente de la liste d'erreurs n'est pas nécessairement correcte.
- **Python** : syntaxe analysée, et test comportemental dédié à is_ipv4(s) par interprétation d'un sous-ensemble AST borné, sans exec/eval/import arbitraire. Quatorze chaînes de test, dont IPv6, bornes, zéros initiaux, Unicode et données invalides. Une implémentation hors sous-ensemble est signalée comme non validable, pas déclarée fausse. Ce n'est pas un validateur universel pour tout programme Python.
- **Format exact** : demandes très explicites de mots littéraux, un mot par ligne, résolues sans appel LLM. Ce résultat est étiqueté expert. Autres formats non garantis, contraintes de longueur vérifiées.
- **Traçabilité** : nombre d'appels, corrections, fiches, temps, débits et arrêts. Les réponses qui échouent aux contrôles sont signalées.
- 14 cas dans la suite (12 anciens + deux nouveaux), verdict par cas et critères fonctionnels séparés. Pas de score de vérité générale.

## Console

/turbo, /boost, /free, /benchmark, /suite, /sources, /facts docker, /docs QUESTION, /calc 12*7, /ip 192.168.10.128/26, /vlsm 192.168.10.0/24 100 50 25 10, /reset, /quit.

Le moteur expert historique sait traiter certaines tâches IPv4/VLSM et diagnostics TCP/DNS clairement spécifiés. Aucun shell ni programme généré n'est exécuté automatiquement. Les tests de commandes sont heuristiques et ne remplacent pas une validation dans un labo.

## Comparer honnêtement

Les deux commandes suivantes utilisent la même suite de 14 questions :
```powershell
.\.venv\Scripts\python.exe suite.py --output astra-assisted.json
.\.venv\Scripts\python.exe suite.py --raw --output astra-raw.json
```
--raw lance FREE avec un seul appel sans fiches, sans outils experts, sans thinking et sans reprise. --model-only désactive les réponses expertes, mais conserve les fiches et les contrôles avec reprises TURBO. Pour comparer différents modèles avec --raw, utiliser le même modèle de test, les mêmes questions et les mêmes réglages; les résultats d'un mode assisté ne sont pas un score intrinsèque du modèle.

```powershell
.\.venv\Scripts\python.exe suite.py --raw --model lfm3:1.7b-qad-q4_0 --output stock.json
.\.venv\Scripts\python.exe suite.py --model-only --output astra-no-experts.json
.\.venv\Scripts\python.exe benchmark.py --mode turbo --repeat 3
Get-Content .\astra-assisted.json -Encoding UTF8
```

Les JSON sont enregistrés en UTF-8 BOM pour Windows PowerShell 5.1. Au besoin, comparer la médiane des temps et inspecter les réponses en erreur. La présence de mots-clés ne garantit pas la justesse. Un résultat expert ne doit pas compter dans la mesure de qualité intrinsèque ou de débit du LLM. Les réponses expertes et génératives sont séparées dans le résumé.

## Comparaison V18 / V20 sur ton PC

```powershell
.\.venv\Scripts\python.exe compare_versions.py --v18 "$HOME\Downloads\ORION-V18\FREE-ORION" --repeat 2
```

Adapter le chemin de V18 selon son emplacement. Le rapport comparison-results.json contient les réponses, les temps, les contrôles et les débits Ollama. Ne pas mélanger le débit génération avec le temps des experts sans appel LLM. Les performances GPU n'ont pas été mesurées pendant le développement. Une tentative de référence réelle V18 sur LFM3-1.7B QAD Q4_0 via llama.cpp CPU (4 threads) a expiré après 240 s, avec génération incomplète (environ 235 tokens dans le journal serveur). Aucun score comparatif de qualité générative n'en est déduit.

## Validation

Tests hérités V15 : 80 allocations VLSM, 4 parcours experts, modes, transport HTTP simulé, encodage des rapports. Nouveaux tests V16 : contrôle IPv4, contrôles de syntaxe/commandes, IP inventées, RAID, format, reprises, mode brut et rejet des AST hors périmètre. Ollama/GPU non disponibles dans l'environnement de développement. Le LFM3 a toutefois été exécuté réellement sur CPU via llama.cpp. Tests V17 + nouveaux tests V18, dont l’intégrité du checkpoint, le fallback, l’inférence ONNX et la reproductibilité du routage. Le benchmark et le self-test peuvent être exécutés sans Ollama. Le débit GPU et la boucle complète Ollama restent à mesurer sur le PC de Rafael. Les poids du LFM3 restent inchangés.
