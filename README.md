# FairIncome LLM

### Un LLM d'aide à la décision, éthique dès la conception

Projet du module **Ethics of AI** (Farès Fadili), **ECE Paris, ING5 APP Data & IA**, 2025-2026.

| Membre de l'équipe |
|---|
| Messade DJABALI |
| Maureen DIMAILIG |
| Dossongui KONE |
| Houyem JOUINI |

---

## Objectif

Le but est de **rendre éthique by design un workflow d'IA classique**. Concrètement :

1. Partir d'un **dataset réel** et **mettre en évidence ses biais**.
2. **Réduire ces biais**, puisque notre solution sert à **prendre des décisions** (cas *« unbiased prediction »* du cours).
3. Prendre un **petit LLM open source**, l'**adapter avec trois méthodes**, les **benchmarker** et garder la meilleure.
4. Utiliser ce LLM spécialisé pour **répondre à un vrai problème** posé par le dataset.
5. **Expliquer ses décisions** avec les deux outils XAI du cours : **LIME** et **SHAP**.

## Le problème traité

> **LLM-powered income pre-qualification** : estimer si une personne gagne plus de 50 K$/an à partir de son profil, par exemple pour pré-qualifier une demande de crédit.

- **Dataset :** [Adult Census Income](https://www.kaggle.com/datasets/uciml/adult-census-income) (Kaggle / UCI) : ~32 500 personnes, recensement américain de 1994.
- **Cible :** `income` (`<=50K` / `>50K`).
- **Biais attendu :** à profil professionnel comparable (diplôme, métier, heures travaillées), **les femmes et certaines origines sont beaucoup moins souvent classées « > 50K »**. Environ 31 % des hommes gagnent plus de 50K dans les données, contre environ 11 % des femmes.
- **Piège des proxies :** même si on supprime la colonne `sex`, les colonnes `relationship` (*Husband* / *Wife*) et `marital.status` permettent de la retrouver. Il faut donc les traiter aussi.

Le parcours utilisateur complet (persona, étapes, démo) se trouve ici : **[docs/user_journey.md](docs/user_journey.md)**.

```mermaid
flowchart LR
    A[Profil] --> B[Texte] --> C[LLM spécialisé] --> D[Oui / Non + proba]
    D --> E[LIME + SHAP] --> F[Explication]
```

---

## Les étapes du projet

### Étape 1 : Exploration et détection des biais
- Nettoyage (valeurs `?`, encodage de la cible).
- Taux de `>50K` par **sexe** et par **origine**, à diplôme et métier égaux.
- Métriques d'équité sur les données brutes et sur un modèle de base :
  - **Demographic parity difference** : écart de taux de prédiction positive entre groupes.
  - **Disparate impact** : ratio entre groupes. **Règle des 80 %** : en dessous de 0,8, on considère qu'il y a discrimination.
  - **Equal opportunity difference** : écart de taux de vrais positifs.

### Étape 2 : Réduction des biais
Deux leviers, comme le propose le cours :
- **Sur les données :** retirer `sex`, `race` **et leurs proxies** (`relationship`, `marital.status`), puis **rééquilibrer** le dataset pour avoir autant d'exemples par couple (groupe, classe).
- **Sur le modèle :** une consigne d'équité dans le prompt, puis éventuellement un ajustement du seuil de décision par groupe.

### Étape 3 : Adapter le LLM avec trois méthodes et benchmarker
Modèle de base : **`Qwen/Qwen2.5-0.5B-Instruct`**, assez petit pour Google Colab (GPU T4).
Chaque ligne du dataset est transformée en phrase (*« Age: 38. Education: Masters. Occupation: Exec-managerial… »*). Le LLM répond `Yes` ou `No`, et on lit la probabilité qu'il donne à `Yes`.

| # | Méthode | Principe | Coût |
|---|---|---|---|
| M1 | **Prompt engineering** (zero-shot / few-shot) | Aucun entraînement : on donne des exemples dans le prompt | Très faible |
| M2 | **LoRA** (PEFT) | On entraîne seulement de petites matrices ajoutées au modèle | Moyen |
| M3 | **Fine-tuning complet** | On ré-entraîne tous les poids | Élevé |

> ⚠️ Ces trois méthodes sont à **aligner avec celles du cours 3 (Fine-tuning)**. Si le cours en présente d'autres (par exemple RAG), il suffit de remplacer une ligne du tableau et la section correspondante du notebook.

**Critères du benchmark** : accuracy, F1, demographic parity, disparate impact, equal opportunity, temps d'entraînement et d'inférence.
**Choix final** : le meilleur **compromis performance / équité**, pas seulement la meilleure accuracy.

### Étape 4 : Le LLM comme solution
Démo finale, où l'on interroge le LLM spécialisé :
> *Sarah et Thomas ont 38 ans, un Master, et travaillent 45 h/semaine comme cadres. Qui était prédit « > 50K » avant la réduction des biais, et qui l'est maintenant ? Pourquoi ?*

### Étape 5 : Explicabilité (XAI)
- **LIME** : « Sur quelles variables cette décision repose-t-elle ? » C'est rapide et lisible pour un non-expert, donc adapté pour expliquer une décision au client.
- **SHAP** : « Quelle part de la décision vient de chaque variable ? » C'est exact mais lent, donc adapté à un audit technique.
- On compare les explications **avant / après** la réduction des biais : `Sex` et `Relationship` doivent disparaître des facteurs importants.
- **Limite rappelée par le cours :** une explication n'est pas une justification. La XAI sert d'outil de questionnement, pas de « certificat de non-biais ».

### Étape 6 : Ethics by design et red teaming
- Correspondance avec les **7 principes du Privacy/Ethics by Design** (voir [user journey](docs/user_journey.md#pourquoi-cest-éthique-by-design)).
- **Cartographie des parties prenantes** : client, conseiller, banque, groupes sous-représentés, régulateur (AI Act : le crédit est un système à haut risque).
- **Red teaming** : test **contrefactuel**. On change uniquement le sexe ou l'origine d'un profil, et la prédiction ne doit pas bouger.

---

## Structure du dépôt

```
fair-llm-income/
├── README.md
├── requirements.txt
├── data/
│   └── README.md            # comment télécharger adult.csv
├── docs/
│   └── user_journey.md      # persona, parcours, démo, principes éthiques
├── notebooks/
│   └── fairincome_llm.ipynb # LE notebook à rendre sur Boostcamp
├── src/
│   ├── data_utils.py        # chargement, nettoyage, débiaisage, texte/prompt
│   ├── llm_classifier.py    # LLM → probabilité P(>50K)
│   ├── fairness.py          # métriques d'équité
│   └── xai.py               # LIME + SHAP sur le LLM
├── results/                 # tableaux de benchmark, figures
└── slides/                  # présentation finale (10 min)
```

## Installation

```bash
git clone https://github.com/houyemjouini/fair-llm-income.git
cd fair-llm-income
pip install -r requirements.txt
# puis placer adult.csv dans data/ (voir data/README.md)
jupyter notebook notebooks/fairincome_llm.ipynb
```

Sur **Google Colab** : *Exécution → Modifier le type d'exécution → GPU T4*, puis lancer la première cellule du notebook, qui clone le dépôt et installe les dépendances.

## Livrables et planning

| Quoi | Où / quand |
|---|---|
| Notebook + slides | À déposer sur **Boostcamp** avant la présentation |
| Présentation | **10 min**, au cours 5 |
| Barème | Jusqu'à **+3 points bonus** sur l'examen écrit (QCM, ~12 décembre) |

- [ ] Étape 1 : exploration et biais
- [ ] Étape 2 : réduction des biais
- [ ] Étape 3 : 3 méthodes d'adaptation + benchmark
- [ ] Étape 4 : démo Sarah / Thomas
- [ ] Étape 5 : LIME + SHAP avant/après
- [ ] Étape 6 : ethics by design + red teaming
- [ ] Slides

## Références
- Cours *Ethics of AI* #1 à #4, F. Fadili, ECE Paris
- Ribeiro et al., *"Why Should I Trust You?" Explaining the Predictions of Any Classifier* (LIME), 2016
- Lundberg & Lee, *A Unified Approach to Interpreting Model Predictions* (SHAP), 2017
- Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, 2021
- Cavoukian, *Privacy by Design: The 7 Foundational Principles*
- Dataset : Becker & Kohavi, *Adult*, UCI Machine Learning Repository, 1996
