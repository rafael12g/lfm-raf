# Entraînement reproductible du routeur NOVA

Ce composant est un classifieur logistique multiclasse entraîné pour choisir une fiche locale, pas un LLM supplémentaire et pas un LoRA de LFM3. 25 classes (24 sujets + hors sujet), 4 096 caractéristiques hachées, 102 425 coefficients/biais appris. Poids int16 exportés en JSON/base64; inférence Python standard sans numpy/sklearn. Pas de mémoire GPU supplémentaire significative.

- topics.txt : corpus original synthétique rédigé pour le projet, 260 exemples train, 51 validation, 52 test (sections séparées par --). Les questions du test visent volontairement les paraphrases lexicales, ce n'est pas une distribution représentative de tous les prompts.
- train_router.py : apprentissage réel de régression logistique, seed 17; calibrage du seuil/marge sur validation avec pénalité des mauvaises récupérations. Les poids sont quantifiés int16 après entraînement. Le premier réglage exploratoire était moins conservateur; le réglage final favorise l'abstention. Les résultats test ne sont donc pas une preuve indépendante de capacité générale.
- router_report.json : résultats détaillés sur validation et test; sélection lexicale historique vs sélection hybride (fallback uniquement si absence d'ancrage). Sur test, 5/52 → 14/52 corrects, mais 1 → 2 récupérations erronées, et 36 sujets pertinents encore non couverts.
- field_eval.json et field_report.json : contrôle additionnel sur 16 requêtes rédigées après entraînement; 7/16 → 8/16. Pas de modification ultérieure du seuil sur ce jeu.
- real_model_report.json : véritables sorties du LFM3-1.7B-QAD-Q4_0 via llama.cpp b11960 sur CPU. Les tests comparent le modèle brut à un appel avec la fiche retrouvée, pas l'intégralité de la boucle Ollama. Aucune mesure GPU. Le test DHCP assisté s'arrête sur la limite volontaire de 64 tokens, il ne constitue donc pas une réponse complète.
- router_weights.json : paramètres appris, nécessaires au fallback. Ce fichier n'est pas un checkpoint de LFM3. Ne pas l'importer dans Ollama.

## Réentraîner (optionnel)

Depuis FREE-NOVA, dans un environnement Python séparé contenant numpy, scipy et scikit-learn :

    py -3 -m pip install numpy scipy scikit-learn
    py -3 train_router.py

Le script écrase les poids et le rapport locaux. Conserver une copie si comparaison souhaitée. Pour ajouter des données, compléter uniquement la première section de chaque classe avant le premier --; garder validation et test distincts. Pour reproduire le score de l'archive, ne pas modifier le corpus. Les tests de non-régression attendent le nombre et le rapport de paramètres de cette version.

Pour désactiver l'inférence apprise, lancer free.py ou suite.py avec --no-learned-router. Le moteur lexical garde toujours la priorité. Aucun code d'entraînement n'est exécuté au démarrage normal.

L'environnement de développement n'a pas de GPU ni PyTorch/PEFT. Les poids GGUF officiels ont été téléchargés et exécutés pour les essais CPU mais ne sont pas redistribués dans ce ZIP. Aucun fine-tuning de LFM3 n'a été effectué.

## ORION V18 : encodeur neuronal français (nouveau)

Le composant NOVA décrit ci-dessus reste utilisable. V18 a ajouté une vraie adaptation de 35 460 121 paramètres de DistilCamemBERT, cinq blocs Transformer et tête. Le checkpoint partiel FP32 de recharge (best_trainable.safetensors) est distribué séparément du ZIP. Le fichier ONNX int8 suffit pour l'inférence. Ce ne sont jamais des poids ou adaptateurs LFM3.

- extra_train.tsv : 104 nouvelles formulations supervisées, uniquement en entraînement. Les titres et faits des fiches locales sont aussi utilisés en entraînement (100 lignes).
- encoder/train_report.json : gradients, valeurs modifiées, nombre de paramètres, historique, validation et checkpoint choisi.
- encoder/eval_report.json : classification et politique de récupération, trois configurations comparées sur les mêmes questions ; seuils calibrés sur validation uniquement.
- encoder/tokenizer.json, router.int8.onnx, prototypes.npy, inference.json : fichiers nécessaires à l'inférence CPU.
- BASE_MODEL_CARD.md, BASE_MODEL_NOTICE.md : provenance et attribution.
- benchmark_encoder.py : reproduction du test de récupération sur le PC (sans Ollama).

L'entraînement utilise Python, PyTorch 2.8 CPU, transformers 4.57.1, safetensors, NumPy ; l'export ONNX utilise en plus onnx 1.19.1 et onnxruntime 1.23.0. Télécharger la révision indiquée du modèle de base et ses fichiers de tokenizer dans un répertoire local. Depuis FREE-ORION, dans un environnement d'entraînement séparé :

    python train_encoder.py --base CHEMIN_DU_MODELE --epochs 3 --threads 4 --batch 12
    python export_encoder.py --base CHEMIN_DU_MODELE

Pour continuer à partir du checkpoint V18, placer le safetensors fourni séparément dans un chemin connu et ajouter `--init-trainable CHEMIN_DU_CHECKPOINT` à train_encoder.py. Les poids gelés sont rechargés depuis le modèle de base d'origine. Le script ne reprend pas les moments de l'optimiseur (nouvelle session AdamW). Les résultats de validation/test ne sont pas un score général de génération. Préserver des partitions indépendantes et ajouter aussi des questions hors des sujets couverts si le corpus évolue.

## HELIOS V20
Les quatre experts ONNX INT8 et la porte top-1 se trouvent dans moe/.
train_report.json audite les gradients et changements de poids; eval_report.json
documente la simulation de calibration et benchmark_report.json le chemin applicatif.
Les rapports du premier entraînement sont dans moe_round1/. Les poids FP32 ne sont
pas dans la distribution runtime. Voir le README racine pour la reproduction.
