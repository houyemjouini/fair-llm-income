# Données

Le dataset n'est pas versionné dans le dépôt.

1. Télécharger **Adult Census Income** sur Kaggle : <https://www.kaggle.com/datasets/uciml/adult-census-income>
2. Placer le fichier `adult.csv` dans ce dossier : `data/adult.csv`

Ou en ligne de commande (avec l'API Kaggle configurée) :

```bash
kaggle datasets download -d uciml/adult-census-income -p data --unzip
```

- ~32 500 lignes, 15 colonnes, issues du recensement américain de 1994
- Cible : `income` (`<=50K` / `>50K`)
- Attributs sensibles : `sex`, `race`
