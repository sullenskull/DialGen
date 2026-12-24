# Voix françaises locales

La référence default_fr.wav est une voix humaine de 8 secondes créée avec
fr-BE-CharlineNeural et une intonation de +4 Hz. Son fichier default_fr.txt
contient la transcription exacte utilisée pour le clonage.

Ajoutez ici un WAV par voix autorisée, de préférence 6 à 8 secondes de français
sans musique. Le moteur lit au maximum 25 secondes. Une transcription exacte
dans un fichier .txt de même nom est facultative. Cliquez sur « Actualiser les
références WAV ». Les références personnelles sont ignorées par Git. Réservez le nom default_fr à la
référence distribuée. Vous pouvez aussi importer un WAV et sa transcription
facultative depuis l’interface DialGen.

## Installation Windows et Python 3.11

Depuis la racine de DialGen, utilisez uniquement le Python de venv_tts pour
les dépendances de [CosyVoice2-EU](https://huggingface.co/hi-paris/CosyVoice2-0.5B-EU).

    py -3.11 -m venv venv_tts
    .\venv_tts\Scripts\python.exe -m pip install --no-deps --extra-index-url https://download.pytorch.org/whl/cu130 -r scripts/requirements-tts.txt
    .\venv_tts\Scripts\python.exe scripts/setup_tts.py
    .\venv_tts\Scripts\python.exe scripts/tts_expressive.py --text "Bonjour, comment allez-vous ?" --output output/bonjour.wav

Le téléchargement initial demande une connexion. La synthèse fonctionne
ensuite hors ligne. Cette installation cible l'inférence française sous Windows.
Elle omet DeepSpeed pour l'entraînement et les normaliseurs chinois et anglais
de WeTextProcessing. Le script de préparation adapte uniquement le frontend
du second environnement. La version utilisée de NumPy est 1.26.4 au lieu
de la 1.26.0 indiquée par le paquet amont. Ces trois écarts sont signalés
par pip check.
