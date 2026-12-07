# Rozpoznávání ručně psaných číslic (CNN, Keras, MNIST)

Autor: DOPLŇ JMÉNO, TŘÍDA

Projekt vychází ze zadání "Využití knihovny Keras pro konvoluční neuronovou síť (CNN)". Aplikace natrénuje CNN na datasetu MNIST a umožní nakreslit číslici myší a nechat ji rozpoznat.

## Historie verzí

1. První commit: původní kód od učitele
2. drawapp.py ve verzi 2
3. mnist.py ve verzi 2
4. Dokumentace (README) a výpis příkazů z terminálu

## Postup

```
cd ~/AI
python3 -m venv venv
source venv/bin/activate
pip install pillow
pip install tensorflow-cpu
python mnist.py
```

V zadání je překlep `pilow`, správně je `pillow`.

## Problémy a řešení

- Jednička se vyhodnocovala jako sedmička: kresba byla jinak velká, posunutá a tenká než čísla v MNIST. Řešení: silnější štětec, ořez, vycentrování a zmenšení číslice, augmentace dat při tréninku.
- Tlačítko Předpovědět nereagovalo: messagebox se neukázal. Výsledek se píše přímo do okna a chyby se zobrazují v okně i v terminálu.
- Chyběla jistota modelu: přidán výpis procent a top 3 tipů.
- Dlouhý kód se nevložil do terminálu: soubory jsem vkládal přes editor nano a kontroloval příkazem `grep -c`.

## Co se změnilo ve verzi 2

drawapp.py: štětec 12 px, předzpracování jako v MNIST (ořez, 20 px, vycentrování podle těžiště), jistota modelu a top 3, výsledek v okně, ošetření chyb.

mnist.py: augmentace (RandomRotation, RandomTranslation, RandomZoom), Dropout 0.3, 12 epoch místo 5.

Úplný výpis příkazů z terminálu je v souboru `postup_terminal.txt`.
