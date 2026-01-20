from pathlib import Path
import json
import numpy as np

from ptablox.config import _parse_simple_yaml, default_j0030_config, write_config, load_config
from ptablox.diagnostics import posterior_summary, compare_summaries, tune_suggestions


def test_simple_yaml_parser_nested():
    cfg = _parse_simple_yaml('''
run:
  niter: 10
  write_csv: true
model:
  timing_params: ["F0", "F1"]
  nfreq: 5
''')
    assert cfg['run']['niter'] == 10
    assert cfg['run']['write_csv'] is True
    assert cfg['model']['timing_params'] == ['F0', 'F1']


def test_default_config_roundtrip(tmp_path):
    p = tmp_path / 'cfg.json'
    cfg = default_j0030_config()
    write_config(cfg, p)
    got = load_config(p)
    assert got['model']['kind'] == 'full_timing_components'
    assert 'checkpoint_interval' in got['run']


def test_posterior_summary_and_compare():
    rng = np.random.default_rng(1)
    chain = rng.normal(size=(50, 2))
    names = ['a', 'b']
    s = posterior_summary(chain, names, burn=5)
    assert set(s) == set(names)
    assert s['a']['ess'] > 0
    c = {'posterior': s}
    comp = compare_summaries(c, c)
    assert comp['ok'] is True
    assert comp['n_compared'] == 2


def test_tune_suggestions():
    sug = tune_suggestions({'a': 0.01, 'b': 0.9, 'c': 0.3}, {'a': 1.0, 'b': 1.0, 'c': 1.0})
    assert sug['a']['action'] == 'decrease'
    assert sug['b']['action'] == 'increase'
    assert sug['c']['action'] == 'keep'
