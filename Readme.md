# Résolution Graphique de Programmation Linéaire (2 Variables)

Application interactive **Streamlit** pour résoudre et analyser graphiquement des programmes linéaires à deux variables ($x_1, x_2$).

## Fonctionnalités
- Saisie d'un problème de maximisation ou de minimisation avec opérateurs `<=`, `<`, `>=`, `>`, `=`.
- Détection des cas : solution unique, infinité de solutions optimales, problème non borné ou infaisable.
- Curseur interactif sous le graphique pour déplacer la droite de la fonction objectif $Z$ en temps réel.
- Génération du problème dual et exportation des formulations en LaTeX.

## Installation et lancement

```bash
pip install -r requirements.txt
streamlit run app.py