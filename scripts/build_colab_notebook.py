#!/usr/bin/env python3
"""Build the private two-model Colab experiment notebook using nbformat."""

from pathlib import Path
import textwrap

import nbformat as nbf


def build_notebook():
    cells = []

    def md(cell_id, source):
        cells.append(nbf.v4.new_markdown_cell(textwrap.dedent(source).strip(), id=cell_id))

    def code(cell_id, source):
        cells.append(nbf.v4.new_code_cell(textwrap.dedent(source).strip(), id=cell_id))

    md("8de0b3a7", """
    # Comparaison sur GPU du CNN personnalisé et d’EfficientNetB0

    ## Objectif

    Comparer deux méthodes de classification des sept catégories de HAM10000 sur les mêmes partitions par lésion.
    Le CNN personnalisé reprend les poids d’un modèle local. EfficientNetB0 part des poids ImageNet.

    **Prérequis** — Préparez les archives privées selon `docs/COLAB_TRAINING.md`.
    Sélectionnez un GPU dans **Exécution → Modifier le type d’exécution**.
    Ce notebook ne contient aucun résultat d’entraînement sur Colab.

    ## Protocole initial

    - L’expérience de référence utilise 6 979 images d’entraînement, 1 542 de validation et 1 494 de test.
    - Le CNN conserve son encodage des métadonnées. EfficientNet apprend le sien sur les images d’entraînement.
    - Le CNN source a déjà effectué 30 époques à 160 pixels. EfficientNet utilise 224 pixels. Les budgets et résolutions diffèrent.
    - Le test a déjà été consulté. Cette comparaison exploratoire ne constitue pas une validation clinique indépendante.
    """)
    md("65cad315", """
    ## Préparation

    ### 1. Connecter Drive et choisir le dossier privé

    Le montage donne au notebook accès à votre Drive. Vérifiez le code et les autorisations avant de continuer.
    Adaptez `DRIVE_PROJECT` au dossier contenant les archives. Choisissez un nouvel `EXPERIMENT_ID` pour chaque comparaison.
    Drive conserve les modèles et les résultats. Colab copie les images sur son disque temporaire.
    """)
    code("bc25e961", """
    from google.colab import drive
    drive.mount('/content/drive')
    from pathlib import Path
    DRIVE_PROJECT = Path('/content/drive/MyDrive/skin-lesion-classification')
    EXPERIMENT_ID = 'comparison_v1'
    INPUTS = DRIVE_PROJECT
    OUTPUTS = DRIVE_PROJECT / 'colab_experiments' / EXPERIMENT_ID
    WORK = Path('/content/skin_cancer_comparison')
    print('Archives :', INPUTS)
    print('Résultats privés :', OUTPUTS)
    """)
    md("1209aeb1", """
    ### 2. Vérifier les archives et les extraire localement

    Les trois fichiers attendus sont `skin_cancer_colab_code.zip`, `HAM10000_data.zip` et `package_manifest.json`.
    Le notebook compare les empreintes SHA-256 au manifeste fourni et refuse les chemins dangereux et les liens symboliques.
    Une session interrompue peut réutiliser les fichiers extraits à l’identique.
    """)
    code("d9129ee3", """
    import hashlib, json, shutil, stat, zipfile
    from pathlib import PurePosixPath

    def sha256(path):
        digest = hashlib.sha256()
        with Path(path).open('rb') as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b''):
                digest.update(block)
        return digest.hexdigest()

    manifest = json.loads((INPUTS / 'package_manifest.json').read_text())
    WORK.mkdir(parents=True, exist_ok=True)
    for filename in ('skin_cancer_colab_code.zip', 'HAM10000_data.zip'):
        spec = manifest['archives'][filename]
        archive = Path('/content') / filename
        if not archive.exists() or sha256(archive) != spec['sha256']:
            shutil.copyfile(INPUTS / filename, archive)
        assert sha256(archive) == spec['sha256'], f'Archive corrompue : {filename}'
        expected = {entry['path']: entry for entry in spec['files']}
        with zipfile.ZipFile(archive) as zipped:
            assert len(zipped.infolist()) == len(expected)
            assert set(zipped.namelist()) == set(expected)
            for item in zipped.infolist():
                name = PurePosixPath(item.filename)
                assert not name.is_absolute() and '..' not in name.parts
                assert not stat.S_ISLNK(item.external_attr >> 16)
                destination = WORK.joinpath(*name.parts)
                assert destination.resolve().is_relative_to(WORK.resolve())
                entry = expected[item.filename]
                if destination.exists():
                    assert sha256(destination) == entry['sha256'], f'Conflit : {destination}'
                    continue
                destination.parent.mkdir(parents=True, exist_ok=True)
                with zipped.open(item) as src, destination.open('xb') as dst:
                    shutil.copyfileobj(src, dst)
                assert sha256(destination) == entry['sha256'], f'Fichier corrompu : {item.filename}'
        print('Vérifié et extrait :', filename)
    assert len(list((WORK / 'data').glob('HAM10000_images_part_*/*.jpg'))) == 10015
    print('10 015 images locales ; checkpoint et partitions sources conservés.')
    """)
    md("2fc4bb02", """
    ### 3. Préparer l’environnement isolé et vérifier le GPU

    Les versions de TensorFlow et Keras correspondent au modèle source d’origine.
    L’installation peut prendre plusieurs minutes. La vérification s’arrête si le GPU est indisponible ou si le chargement du CNN échoue.
    """)
    code("6586b7af", """
    import os, subprocess, sys
    assert (3, 11) <= sys.version_info[:2] < (3, 13), 'Runtime Python 3.11 ou 3.12 requis pour cette expérience.'
    ENV = Path('/content/skin_cancer_gpu_env')
    if not (ENV / 'bin/python').exists():
        subprocess.run([sys.executable, '-m', 'venv', str(ENV)], check=True)
    PYTHON = str(ENV / 'bin/python')
    subprocess.run([PYTHON, '-m', 'pip', 'install', '-q', '-r', str(WORK / 'requirements-colab.txt')], check=True)
    PROCESS_ENV = dict(os.environ, PYTHONUNBUFFERED='1', TF_FORCE_GPU_ALLOW_GROWTH='true',
                       KERAS_HOME='/content/keras_cache', MPLCONFIGDIR='/content/mpl_cache')
    PROCESS_ENV.pop('SKIN_CANCER_TF_DATA_DEBUG', None)  # Mac-only fallback is unnecessary on Colab GPU.
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    preflight = '''import json, tensorflow as tf
    from pathlib import Path
    from src import model as registry
    devices = tf.config.list_physical_devices('GPU')
    assert devices, 'Aucun GPU TensorFlow utilisable : sélectionner un GPU Colab.'
    model = tf.keras.models.load_model('source_run/models/custom_cnn_best.keras', compile=False)
    inputs = [tf.zeros([1, *tensor.shape[1:]]) for tensor in model.inputs]
    result = model(inputs if len(inputs) > 1 else inputs[0], training=False)
    assert result.shape == (1, 7)
    print(json.dumps({'tensorflow': tf.__version__, 'keras': tf.keras.__version__, 'gpus': [str(d) for d in devices], 'cnn_parameters': model.count_params()}))
    '''
    checked = subprocess.run([PYTHON, '-c', preflight], cwd=WORK, env=PROCESS_ENV, check=True, capture_output=True, text=True)
    print(checked.stdout)
    (OUTPUTS / 'gpu_preflight.json').write_text(checked.stdout.strip() + '\\n')
    frozen = subprocess.run([PYTHON, '-m', 'pip', 'freeze'], check=True, capture_output=True, text=True)
    (OUTPUTS / 'environment.txt').write_text(frozen.stdout)
    """)
    md("be46a142", """
    ## Entraînement

    ### 4. Figer le plan et préparer les commandes

    Les deux modèles sont sélectionnés selon la **macro-F1 de validation**. Le post-traitement est ajusté sur la validation
    après l’entraînement, avec un seul modèle par architecture et huit vues géométriques identiques.
    Les points de contrôle sont enregistrés sur Drive à chaque époque.
    Le notebook conserve les entraînements interrompus sans restaurer automatiquement l’état de l’optimiseur.
    """)
    code("b5f5571b", """
    PLAN = {'schema_version': 1, 'seed': 42, 'cnn_extra_epochs': 15, 'transfer_epochs': 25,
            'cnn_learning_rate': 3e-5, 'transfer_learning_rate': 3e-4,
            'finetune_learning_rate': 3e-5, 'freeze_epochs': 3, 'unfreeze_last_n': 40,
            'monitor': 'macro_f1', 'scale_objective': 'macro_f1', 'tta_rounds': 7,
            'ensemble_top_k': 1, 'source_checkpoint_sha256': sha256(WORK / 'source_run/models/custom_cnn_best.keras'),
            'source_splits_sha256': sha256(WORK / 'source_run/splits.csv'),
            'code_archive_sha256': manifest['archives']['skin_cancer_colab_code.zip']['sha256'],
            'test_status': 'previously_inspected_exploratory'}
    plan_path = OUTPUTS / 'experiment_plan.json'
    if plan_path.exists():
        assert json.loads(plan_path.read_text()) == PLAN, 'Plan différent : choisir un nouvel EXPERIMENT_ID.'
    else:
        plan_path.write_text(json.dumps(PLAN, indent=2))

    def run(arguments, log_name):
        with (OUTPUTS / log_name).open('a') as log:
            process = subprocess.Popen([PYTHON, *map(str, arguments)], cwd=WORK, env=PROCESS_ENV,
                                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            try:
                for line in process.stdout:
                    print(line, end='')
                    log.write(line)
                    log.flush()
                status = process.wait()
            except BaseException:
                process.terminate()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                raise
        if status:
            raise RuntimeError(f'Échec de la commande (code {status}). Consultez {log_name}.')

    def train_once(name, extra):
        target = OUTPUTS / name
        if (target / 'training_summary.json').exists() and (target / 'run_config.json').exists():
            print('Entraînement déjà terminé :', name)
            return
        if target.exists() and any(target.iterdir()):
            raise RuntimeError(f'Entraînement incomplet conservé dans {target}. Reprise explicite requise.')
        run(['-m', 'src.train', '--data-dir', WORK / 'data', '--results-dir', OUTPUTS,
             '--run-name', name, '--seed', 42, '--balanced-sampling', '--tabular', '--ema',
             '--monitor-metric', 'macro_f1', '--no-epoch-scale-tuning', '--scale-objective', 'macro_f1',
             '--top-k-checkpoints', 1, '--early-stopping-patience', 7, *extra], name + '_training.log')
    """)
    md("a1079212", """
    ### 5. Affiner le CNN personnalisé

    Le modèle reprend les poids existants avec un nouvel optimiseur et un taux d’apprentissage réduit.
    Les résultats sont enregistrés séparément de l’expérience source.
    """)
    code("08c43199", """
    CNN_RUN = 'custom_cnn_finetuned'
    train_once(CNN_RUN, ['--model-family', 'custom_cnn', '--initial-run-dir', WORK / 'source_run',
                         '--epochs', PLAN['cnn_extra_epochs'], '--batch-size', 64,
                         '--learning-rate', PLAN['cnn_learning_rate']])
    """)
    md("0b5d7a13", """
    ### 6. Entraîner EfficientNetB0 préentraîné

    Keras télécharge les poids ImageNet dans le cache temporaire de Colab.
    Après trois époques sur la tête de classification, les dernières couches sont partiellement affinées.
    Les couches de normalisation par lots restent figées. Le manifeste fourni impose la même partition que celle du CNN.
    """)
    code("f6cfd13f", """
    TRANSFER_RUN = 'efficientnetb0_imagenet'
    train_once(TRANSFER_RUN, ['--model-family', 'transfer', '--backbone', 'efficientnetb0',
                              '--backbone-weights', 'imagenet', '--split-manifest', WORK / 'source_run/splits.csv',
                              '--image-size', 224, '--batch-size', 32, '--epochs', PLAN['transfer_epochs'],
                              '--learning-rate', PLAN['transfer_learning_rate'],
                              '--freeze-epochs', PLAN['freeze_epochs'], '--unfreeze-last-n', PLAN['unfreeze_last_n'],
                              '--finetune-learning-rate', PLAN['finetune_learning_rate']])
    """)
    md("90bfe1f3", """
    ## Vérification et évaluation

    ### 7. Contrôler les partitions, finaliser et évaluer les deux modèles

    L’entraînement et la calibration excluent les données de test.
    L’audit utilise 2 000 rééchantillonnages par lésion pour estimer l’incertitude conditionnelle à chaque modèle entraîné.
    """)
    code("396df29f", """
    import csv
    def memberships(path):
        with path.open() as handle:
            rows = list(csv.DictReader(handle))
        assert len(rows) == 10015 and len({row['image_id'] for row in rows}) == 10015
        return {row['image_id']: (row['lesion_id'], row['split'], row['label']) for row in rows}
    source_membership = memberships(WORK / 'source_run/splits.csv')
    for name in (CNN_RUN, TRANSFER_RUN):
        assert memberships(OUTPUTS / name / 'splits.csv') == source_membership
        run(['scripts/audit_data_integrity.py', '--results-dir', OUTPUTS, '--run-name', name,
             '--data-dir', WORK / 'data', '--hash-check'], name + '_integrity.log')
        if not (OUTPUTS / name / 'test_metrics.json').exists():
            run(['scripts/finalize_run.py', '--results-dir', OUTPUTS, '--run-name', name,
                 '--data-dir', WORK / 'data', '--ensemble-top-k', 1, '--tta-rounds', 7,
                 '--tta-scheme', 'dihedral_v2', '--scale-objective', 'macro_f1'], name + '_finalize.log')
            run(['-m', 'src.evaluate', '--results-dir', OUTPUTS, '--run-name', name,
                 '--data-dir', WORK / 'data', '--ensemble-top-k', 1, '--tta-rounds', 7,
                 '--strict-run-config'], name + '_evaluate.log')
        audit = OUTPUTS / name / 'rigor_audit'
        if not (audit / 'audit.json').exists():
            run(['-m', 'scripts.audit_prediction_rigor', '--run-dir', OUTPUTS / name,
                 '--output-dir', audit, '--replicates', 2000, '--seed', 20260909], name + '_uncertainty.log')
    """)
    md("b2d072ee", """
    ## Résultats

    ### 8. Comparer les métriques et les erreurs

    Les fichiers JSON conservent les métriques brutes et ajustées.
    Le rappel moyen des trois classes positives exige une classification exacte dans chaque classe.
    La sensibilité binaire accepte toute prédiction dans le groupe `mel`, `bcc`, `akiec` pour une image de ce groupe.
    La catégorie `akiec` est mixte. Ce regroupement ne définit aucun critère clinique validé.
    """)
    code("f2b8f19f", """
    import pandas as pd
    from IPython.display import Image, display
    run(['scripts/compare_runs.py', '--results-dir', OUTPUTS,
         '--runs', f'{CNN_RUN},{TRANSFER_RUN}', '--output', OUTPUTS / 'comparison.csv'], 'comparison.log')
    rows = []
    for name in (CNN_RUN, TRANSFER_RUN):
        audit = json.loads((OUTPUTS / name / 'rigor_audit/audit.json').read_text())
        metrics = json.loads((OUTPUTS / name / 'test_metrics.json').read_text())
        row = {'model': name}
        for metric in ('accuracy', 'macro_f1', 'balanced_accuracy', 'macro_auc_ovr',
                       'malignant_sensitivity', 'benign_specificity', 'malignant_precision'):
            interval = audit['comparison']['model'][metric]
            estimate, lower, upper = interval['estimate'], interval['lower'], interval['upper']
            row[metric] = 'indéfini' if estimate is None else f"{100*estimate:.1f}%"
            if lower is not None and upper is not None:
                row[metric] += f" [{100*lower:.1f}–{100*upper:.1f}]"
        row['raw_macro_f1'] = metrics['raw_without_inference_scaling']['macro_f1']
        rows.append(row)
    summary = pd.DataFrame(rows).set_index('model')
    display(summary.T)
    summary.to_csv(OUTPUTS / 'comparison_with_intervals.csv')
    for name in (CNN_RUN, TRANSFER_RUN):
        print(name)
        display(Image(filename=str(OUTPUTS / name / 'plots/confusion_matrix_test.png'), width=650))
    print('Modèles, courbes, métriques, prédictions et rapports sauvegardés dans :', OUTPUTS)
    """)
    md("0beb70a7", """
    ## Interprétation et reprise

    Indiquez pour chaque modèle sa provenance, sa résolution, son budget d’entraînement et ses intervalles d’incertitude.
    Les intervalles bootstrap ne mesurent pas la variabilité entre plusieurs entraînements.

    Après une déconnexion, remontez Drive et relancez les étapes de configuration.
    Le notebook réutilise les entraînements terminés. Un entraînement incomplet demande une reprise explicite.
    Le disque `/content` est temporaire. Drive conserve les résultats.

    Consultez les [limites et le stockage Colab](https://research.google.com/colaboratory/faq.html)
    et le [guide d’installation de TensorFlow sur GPU](https://www.tensorflow.org/install/pip).
    """)
    notebook = nbf.v4.new_notebook(cells=cells)
    notebook.metadata = {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                         'language_info': {'name': 'python'}, 'accelerator': 'GPU',
                         'colab': {'name': 'colab_model_comparison.ipynb', 'provenance': []}}
    nbf.validate(notebook)
    return notebook


def main():
    target = Path(__file__).resolve().parents[1] / 'notebooks' / 'colab_model_comparison.ipynb'
    target.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(build_notebook(), target)
    print(target)


if __name__ == '__main__':
    main()
