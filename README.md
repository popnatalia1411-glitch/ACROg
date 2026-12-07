# Acro Planor: oboseala pilotului de planor în zborul acrobatic

Proiect care estimează cât de solicitant este un program de acrobatie cu planorul pentru un anumit pilot, într-o anumită zi.

## Demo

Aplicația web este fișierul `index.html`. Cu GitHub Pages activat, se deschide la adresa `https://<utilizator>.github.io/<nume-depozit>/`.

## Componente

- **Aplicația web (demo)**: catalog de 34 de figuri Aresti cu G+ și G−, constructor de program, datele pilotului (înălțime, greutate, vârstă, somn, zboruri pe zi, pauză) și indicele de sănătate verde / galben / roșu.
- **`acro_ml.py`**: generează setul de date simulat cu modelul expert din aplicație, antrenează și compară modele de regresie și de clasificare, optimizează hiperparametrii și explică modelele cu SHAP.
- **`figs.json`**: catalogul de figuri (G maxim, G minim, durată, înălțime pierdută, dezorientare, complexitate).

## Rulare

```bash
pip install numpy pandas scikit-learn shap matplotlib
python acro_ml.py
```

Durează câteva minute. Rezultatele apar în `out/` (o copie a rezultatelor din documentație e în folderul `rezultate/`):

- `rezultate.json`: metricile tuturor modelelor
- `date_simulate.csv`: setul de date
- graficele: `fig_comparatie.png`, `fig_confuzie.png`, `fig_regresie.png`, `fig_shap.png`

Sămânța aleatoare este fixă (42), deci rezultatele se pot reproduce.

## Rezultate (set de test)

| Sarcină | Cel mai bun model | Rezultat |
|---|---|---|
| Oboseala (0–100) | Gradient Boosting | MAE 3,80 · R² 0,924 |
| Clasa de risc | Gradient Boosting | acuratețe 82,3% · F1 macro 0,811 |

## Limitări

Datele sunt simulate, nu măsurate pe piloți reali. Proiectul nu înlocuiește medicul aeronautic, manualul de zbor al planorului sau instructorul.

## Instrumente folosite

Python, scikit-learn, SHAP, Matplotlib. Asistenți AI: Claude, ChatGPT și Gemini.
