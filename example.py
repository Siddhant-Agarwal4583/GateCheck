"""Compare a working channel gate with a detached attention map."""
from a_star_research.src.gatecheck import (
    Case, DetachedSigmoidGate, SigmoidChannelGate, Thresholds, run_probe,
)


def main():
    for gate, faulty in [(SigmoidChannelGate, False), (DetachedSigmoidGate, True)]:
        case = Case(case_id=gate.__name__, family="channel",
                    mutation="detached" if faulty else "none",
                    expected_fault=faulty, channels=4, factory=lambda: gate(4))
        row = run_probe(case, seed=17, height=8, width=9, batch=4,
                        distribution="gaussian", thresholds=Thresholds())
        print(f"{case.case_id}: gradient_isolated={row['gradient_isolated']}, "
              f"detected_fault={row['detected_fault']}")


if __name__ == "__main__":
    main()
