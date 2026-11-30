# User journey — FairIncome LLM

## Le persona

**Claire, conseillère dans une banque.** Elle reçoit des demandes de crédit et doit pré-qualifier les dossiers : *ce client a-t-il probablement un revenu supérieur à 50 K$/an ?* Elle n'a pas toujours les fiches de paie, alors elle s'appuie sur un assistant IA.

Ce qui l'inquiète : *« Si l'IA refuse un dossier, je dois pouvoir expliquer pourquoi au client, et je ne veux pas discriminer qui que ce soit. »*

## Le parcours

```mermaid
journey
    title Claire pré-qualifie un dossier avec FairIncome LLM
    section 1. Saisie du profil
      Renseigner âge, diplôme, métier, heures/semaine: 4: Claire
      Le profil est transformé en texte pour le LLM: 5: Système
    section 2. Prédiction
      Le LLM spécialisé estime P(revenu > 50K): 5: Système
      Claire lit la réponse Oui / Non + probabilité: 4: Claire
    section 3. Explication
      LIME liste les facteurs clés du dossier: 5: Système
      SHAP chiffre la contribution de chaque variable: 5: Système
      Claire explique la décision au client: 5: Claire, Client
    section 4. Contrôle éthique
      Vérifier que sexe et origine ne pèsent pas: 5: Système
      Claire peut contester / passer en revue humaine: 4: Claire
```

## Ce qui se passe dans les coulisses

```mermaid
flowchart LR
    A[Profil client<br/>âge, diplôme, métier...] --> B[Sérialisation<br/>ligne → phrase]
    B --> C[LLM spécialisé<br/>Qwen2.5-0.5B adapté]
    C --> D[P revenu > 50K]
    D --> E{Seuil 0.5}
    E -->|Oui| F[Dossier pré-qualifié]
    E -->|Non| G[Revue complémentaire]
    D --> H[LIME<br/>facteurs principaux]
    D --> I[SHAP<br/>contribution chiffrée]
    H --> J[Explication pour Claire et le client]
    I --> J
```

## Exemple de démo (présentation finale)

> **Question au LLM :** Sarah et Thomas ont tous les deux 38 ans, un Master, travaillent 45 h/semaine comme cadres (*Exec-managerial*) dans le privé. Qui était prédit « > 50K » **avant** la réduction des biais, et qui l'est **maintenant** ? Pourquoi ?

| | Modèle biaisé (avant) | Modèle équitable (après) |
|---|---|---|
| Thomas | probablement « Oui » | « Oui » |
| Sarah | probablement « Non » ou proba plus faible | « Oui », même proba que Thomas |
| Explication LIME/SHAP | `Sex = Female` et `Relationship = Wife` tirent la proba vers le bas | Seuls diplôme, métier, heures et âge comptent |

*(Les résultats réels seront remplis après l'entraînement.)*

## Pourquoi c'est « éthique by design »

| Principe du cours | Comment on l'applique |
|---|---|
| Proactif, pas réactif | Les biais sont mesurés **avant** d'entraîner le modèle |
| Par défaut | Le modèle livré est la version débiaisée, sans réglage à faire |
| Intégré | Les attributs sensibles et leurs proxies sont retirés dans le pipeline lui-même |
| Somme positive | Le benchmark compare performance **et** équité, pas l'une contre l'autre |
| Bout en bout | Données → entraînement → prédiction → explication |
| Transparence | Chaque décision est accompagnée d'une explication LIME + SHAP |
| Centré utilisateur | Claire garde la main : l'IA pré-qualifie, l'humain décide |

**Cartographie des parties prenantes :** le client (impacté directement), Claire (doit justifier), la banque (risque juridique, AI Act : le crédit est un système **à haut risque**), et les groupes sous-représentés dans les données.

**Red teaming éthique :** que se passe-t-il si on change uniquement le sexe ou l'origine d'un profil ? La prédiction doit rester identique (test contrefactuel, dans le notebook).
