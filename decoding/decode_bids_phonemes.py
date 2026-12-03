import sys
import logging

import hydra
from omegaconf import DictConfig, OmegaConf
from pathlib import Path
import numpy as np
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.decomposition import PCA
from mne_bids import BIDSPath

sys.path.insert(0, str(Path(__file__).resolve().parent))

from utils.dataset import PhonemeDatasetBIDS, build_output_path
from utils.decoders import DimRedReshape, NaNImputer3D, decodeResultsBIDS

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)

PS2ARPA = {
    'a': 'AA', 'ae': 'EH', 'i': 'IY', 'u': 'UW',
    'b': 'B', 'p': 'P', 'v': 'V', 'g': 'G', 'k': 'K',
    'UH': 'UW', 'AE': 'EH'
}
# TARGET_EVENT_ID = {
#     'AA': 1, 'AE': 2, 'AH': 3, 'AO': 4, 'AY': 5, 'B': 6, 'D': 7,
#     'EH': 8, 'EY': 9, 'F': 10, 'G': 11, 'HH': 12, 'IH': 13,
#     'IY': 14, 'JH': 15, 'K': 16, 'L': 17, 'M': 18, 'N': 19,
#     'OW': 20, 'P': 21, 'R': 22, 'S': 23, 'T': 24, 'UW': 25,
#     'V': 26, 'W': 27, 'Z': 28,
# }

PHONEMES = (
    # Bilabial
    'P', 'B', 'M',
    # Labiodental
    'F', 'V',
    # Dental
    'TH', 'DH',
    # Alveolar
    'T', 'D', 'N',
    'S', 'Z',
    # Postalveolar
    'CH', 'JH',
    'SH', 'ZH',
    # Velar
    'NG', 'K', 'G',
    # Palatal
    'Y',
    # Alveolar / postalveolar approximants
    'L', 'R',
    # Labial-velar
    'W',
    # Glottal
    'HH',
    # Front vowels (high -> low)
    'IY', 'IH', 'EY', 'EH', 'AE',
    # Central vowels
    'AH', 'ER',
    # Back vowels (high -> low)
    'UW', 'UH', 'OW', 'AO', 'AA',
    # Diphthongs
    'AY', 'AW', 'OY',
)

PHONEME_TO_EVENT = {
    phoneme: i
    for i, phoneme in enumerate(PHONEMES, start=1)
}

EVENT_TO_PHONEME = {
    event: phoneme
    for phoneme, event in PHONEME_TO_EVENT.items()
}


def load_data(bids_root, patient, phoneme_idx, n_phons, tw,
              elec_roi=None, nan_bad_chans=True,
              description=None, suffix=None, extension=None,
              task='phonemes', datatype='ieeg'):
    dataset = PhonemeDatasetBIDS(
        bids_root, patient, phoneme_idx, n_phons, tw,
        elec_roi=elec_roi, nan_bad_chans=nan_bad_chans,
        description=description, suffix=suffix,
        extension=extension, task=task, datatype=datatype)
    X, y = dataset.get_data()
    logger.info(f'Loaded data: X={X.shape}, y={y.shape}, '
                f'tw={dataset.twEpoch}')

    y = map_labels(y, dataset.label_dict)

    return X, y, dataset.twEpoch


def map_labels(y, label_dict):
    label_phons = [label_dict[lab] for lab in y]
    label_phons = [PS2ARPA.get(p, p) for p in label_phons]
    y = np.array([PHONEME_TO_EVENT[str(p).strip()] for p in label_phons])

    return y


def get_ctx_rois(roi, hemi=None, roi_dict=None):
    # default to both hemispheres if not specified
    if hemi is None:
        hemi = ('lh', 'rh')

    if roi_dict is not None:
        roi = roi_dict.get(roi, roi)

    return {
        f"ctx_{h}_{region}"
        for h in hemi
        for region in roi
    }


@hydra.main(version_base=None, config_path="config",
            config_name="decode_phonemes")
def main(cfg: DictConfig) -> None:
    missing_keys = OmegaConf.missing_keys(cfg)
    if missing_keys:
        raise RuntimeError(f'Missing configuration keys: {missing_keys}')

    logger.info(f'Running with configuration:\n{OmegaConf.to_yaml(cfg)}')

    bids_root = Path(cfg.bids_root).expanduser()

    tw = (OmegaConf.to_container(cfg.time_window)
          if cfg.time_window is not None else [None, None])

    # get ROI labels
    if cfg.roi is not None:
        rois = get_ctx_rois(cfg.roi, cfg.hemi, cfg.roi_dict)
        logger.info(f'Target ROI: specified {cfg.roi}, resolved {rois}')
    else:
        rois = None
        logger.info('No ROI specified.')

    logger.info(f'Loading data for subject {cfg.patient}...')
    # dataset = PhonemeDatasetBIDS(
    #     bids_root, cfg.patient, cfg.phoneme_idx, cfg.n_phons, tw,
    #     elec_roi=rois, nan_bad_chans=True,
    #     description=cfg.description, suffix=cfg.suffix,
    #     extension=cfg.extension, task=cfg.task, datatype=cfg.datatype)
    # X, y = dataset.get_data()
    X, y, tw = load_data(
        bids_root, cfg.patient, cfg.phoneme_idx, cfg.n_phons, tw,
        elec_roi=rois, nan_bad_chans=True,
        description=cfg.description, suffix=cfg.suffix,
        extension=cfg.extension, task=cfg.task, datatype=cfg.datatype)
    logger.info(f'Loaded data: X={X.shape}, y={y.shape}, '
                f'tw={tw}')

    imputer = NaNImputer3D()
    pca = DimRedReshape(PCA, n_components=cfg.pca_variance)
    clf = SVC(kernel=cfg.svm_kernel, class_weight='balanced')
    model = make_pipeline(imputer, pca, clf)

    decoder = decodeResultsBIDS(
        model=model, nFolds=cfg.n_folds, nIter=cfg.n_iter)
    logger.info(f'Running decoding ({cfg.n_iter} iterations, '
                f'{cfg.n_folds} folds, chance={cfg.compute_chance})...')
    decoder.run_decoding(X, y, compute_chance=cfg.compute_chance)

    if cfg.results_root is not None:
        results_root = Path(cfg.results_root).expanduser()
    else:
        results_root = bids_root.parent / 'decoding'

    descriptor = 'decode(patientSpecific)'
    if cfg.compute_chance:
        descriptor += '(chance)'
    outpath = build_output_path(
                    results_root, descriptor, cfg.patient,
                    cfg.task, cfg.description, cfg.datatype, cfg.suffix, tw,
                    cfg.phoneme_idx, output_suffix=cfg.output_suffix)
    outpath.mkdir(exist_ok=True)
    logger.info(f'Saving results to {outpath.fpath}')
    decoder.save_results(outpath.fpath, overwrite=True)


if __name__ == "__main__":
    main()
