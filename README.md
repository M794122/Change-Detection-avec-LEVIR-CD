# Change Detection avec LEVIR‑CD

Une application interactive de détection de changements entre deux
images temporelles basée sur une architecture Siamese U‑Net, entraînée
pour détecter les modifications (par exemple expansions/constructions)
entre deux images aériennes ou satellites.

------------------------------------------------------------------------

## 🧠 Description

Cette application Streamlit vous permet de :

-   Charger deux images (avant / après)
-   Détecter les zones de changement via un modèle Siamese U‑Net
-   Générer des métriques quantitatives sur les changements détectés
-   Fournir une interprétation automatique des résultats

Le modèle produit un masque de changement indiquant les zones modifiées
entre les deux images.

------------------------------------------------------------------------

## 🚀 Fonctionnalités

✔ Interface utilisateur simple avec Streamlit\
✔ Détection de changements entre deux images\
✔ Masque de changement généré automatiquement\
✔ Overlay des zones modifiées\
✔ Indicateurs quantitatifs (pourcentage modifié, nombre de régions,
continuité)\
✔ Interprétation automatique des résultats

------------------------------------------------------------------------

## 📁 Structure du projet

├── app.py \# Application Streamlit principale\
├── test_model.py \# Script de test du modèle\
├── siamese_unet.weights.h5 \# Poids du modèle entraîné\
└── README.md \# Documentation

------------------------------------------------------------------------

## 📦 Installation

### 1️⃣ Cloner le dépôt

``` bash
git clone https://github.com/M794122/Change-Detection-avec-LEVIR-CD.git
cd Change-Detection-avec-LEVIR-CD
```

### 2️⃣ Créer un environnement virtuel

``` bash
python -m venv venv
source venv/bin/activate   # macOS / Linux
venv\Scripts\activate    # Windows
```

### 3️⃣ Installer les dépendances

``` bash
pip install -r requirements.txt
```

Exemple minimal de requirements.txt :

streamlit\
tensorflow\
numpy\
scipy\
pillow

------------------------------------------------------------------------

## 🧪 Exécuter l'application

``` bash
streamlit run app.py
```

Puis dans votre navigateur :

1.  Charger une image AVANT\
2.  Charger une image APRÈS\
3.  Lancer la détection de changement

L'application affichera : - Le masque de changement - L'overlay des
zones en rouge - Les indicateurs quantitatifs - Une interprétation
automatique

------------------------------------------------------------------------

## 🧰 Tester le modèle

``` bash
python test_model.py
```

Vous pouvez modifier ce script pour tester d'autres images.

------------------------------------------------------------------------

## 📚 Dataset

Le projet est basé sur le dataset LEVIR‑CD, un benchmark de référence
pour la détection de changements dans des images satellites
bitemporelles.

------------------------------------------------------------------------

## 🤝 Contributions

Les contributions sont les bienvenues !\
N'hésitez pas à ouvrir une issue ou une pull request.

------------------------------------------------------------------------

## 📜 Licence

Projet à usage académique et pédagogique. Ajoutez une licence adaptée
selon vos besoins.
