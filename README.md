# GateCheck

GateCheck tests whether learned gates and attention components behave as intended. A gate can produce the right tensor shape while its parameters receive no gradient. Other bugs can make a sample's output depend on unrelated samples in its batch.

## Try a working gate and a broken one

Use Python 3.12 on Linux with a CPU. From the repository root, run the following commands in Bash.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python example.py
```

[The example](example.py) runs the same probe on two channel gates. The second gate detaches the attention map from the computation graph. Look for the change in the gradient flag.

```text
SigmoidChannelGate: gradient_isolated=False, detected_fault=False
DetachedSigmoidGate: gradient_isolated=True, detected_fault=True
```

To test a new spatial gate, adapt the factory in the example. Follow the [GateBase interface](a_star_research/src/gatecheck.py) and expose the attention map and forward computation. Check that the assumptions fit your component. For example, a constant map can be intentional, and a batch-coupling warning needs interpretation for layers designed to share information across samples.

## Reproduce the benchmarks

Run the seven tests on their own with the following command.

```bash
PYTHONPATH=a_star_research/src python -m pytest -q a_star_research/tests
```

For the tests, controlled benchmarks, patch replays, framework comparison and plots, run `bash run_benchmarks.sh`. This recreates files in `a_star_research/results/` and `a_star_research/figures/`. Save any previous outputs you want to keep before rerunning.

### Controlled results

The spatial and sequence benchmarks cover 96 configurations across 17,280 executions. The table counts each configuration once. See the generated `extended_probe_strategy_ablation.csv` for the intermediate comparisons.

| Checks | Faulty configurations detected | Valid controls flagged |
| --- | ---: | ---: |
| Runtime and shape | 6 / 63 | 0 / 33 |
| Full GateCheck | 63 / 63 | 0 / 33 |

These results describe deliberately constructed cases. They do not estimate the detection rate for arbitrary models.

## Explore the implementation

- [Spatial gates](a_star_research/src/gatecheck.py) and [sequence gates](a_star_research/src/sequence_gatebench.py) test numerical behavior, input sensitivity, forward effects, gradients and batch independence.
- [Patch replays](a_star_research/src/real_fault_pilot.py) isolate five bugs and their fixes from Transformers and Diffusers. They reproduce specific behaviors without running full historical checkouts.
- [Framework comparison](a_star_research/src/cross_framework_check.py) checks whether PyTorch and JAX agree on matched cases.
- [Tests](a_star_research/tests) show how to assert expected decisions for faulty and valid cases.

The original research archive remains available in this repository. The benchmark runner excludes the separate reviewer analysis and [MRI case study](a_star_research/src/reanalyze_case_study.py). The latter requires patient and slice metrics under `research/results/` that are absent from the supplied package. No patient data are needed for the benchmarks above.

## License

GateCheck code is available under the [MIT License](LICENSE). Third-party materials retain their respective licenses.
