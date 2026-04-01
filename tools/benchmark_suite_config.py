from copy import deepcopy


DEFAULT_PRED_LENS = [96, 192, 336, 720]

BENCHMARKS = {
    'ECL': {
        'dataset_label': 'ECL',
        'root_path': './dataset/electricity/',
        'data_path': 'electricity.csv',
        'data': 'custom',
        'features': 'M',
        'seq_len': 96,
        'label_len': 48,
        'enc_in': 321,
        'dec_in': 321,
        'c_out': 321,
        'e_layers': 3,
        'd_layers': 1,
        'd_model': 512,
        'd_ff': 512,
        'n_heads': 8,
        'batch_size': 16,
        'learning_rate': 0.0005,
        'des': 'OfficialRepro',
        'model_id_prefix': 'ECL_96',
    },
    'Traffic': {
        'dataset_label': 'Traffic',
        'root_path': './dataset/traffic/',
        'data_path': 'traffic.csv',
        'data': 'custom',
        'features': 'M',
        'seq_len': 96,
        'label_len': 48,
        'enc_in': 862,
        'dec_in': 862,
        'c_out': 862,
        'e_layers': 4,
        'd_layers': 1,
        'd_model': 512,
        'd_ff': 512,
        'n_heads': 8,
        'batch_size': 16,
        'learning_rate': 0.001,
        'des': 'OfficialRepro',
        'model_id_prefix': 'traffic_96',
    },
    'Weather': {
        'dataset_label': 'Weather',
        'root_path': './dataset/weather/',
        'data_path': 'weather.csv',
        'data': 'custom',
        'features': 'M',
        'seq_len': 96,
        'label_len': 48,
        'enc_in': 21,
        'dec_in': 21,
        'c_out': 21,
        'e_layers': 3,
        'd_layers': 1,
        'd_model': 512,
        'd_ff': 512,
        'n_heads': 8,
        'batch_size': 32,
        'learning_rate': 0.0001,
        'des': 'OfficialRepro',
        'model_id_prefix': 'weather_96',
    },
}

STRESS_TESTS = {
    'PEMS07HighDim': {
        'script': './scripts/multivariate_forecasting/HighDimPEMS07/iTransformer.sh',
    },
    'PhysioNet2012': {
        'script': './scripts/multivariate_forecasting/MedicalRecords/iTransformer.sh',
    },
}


def benchmark_names():
    return list(BENCHMARKS.keys())


def stress_test_names():
    return list(STRESS_TESTS.keys())


def build_benchmark_spec(name, pred_len):
    if name not in BENCHMARKS:
        raise KeyError(f'Unknown benchmark: {name}')
    spec = deepcopy(BENCHMARKS[name])
    spec['name'] = name
    spec['pred_len'] = pred_len
    spec['model_id'] = f"{spec['model_id_prefix']}_{pred_len}"
    return spec
