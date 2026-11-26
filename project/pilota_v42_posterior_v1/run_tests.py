#!/usr/bin/env python3
"""Esecutore dei test del pacchetto, con riepilogo per modulo.

  python -B run_tests.py            # tutti i test
  python -B run_tests.py --verbose

I test che richiedono lo stack scientifico (scipy/torch/sbi/matplotlib) sono
dichiarati con skip esplicito quando quell'ambiente non c'e: il riepilogo finale
elenca quanti test sono stati SALTATI e il motivo, cosi un ambiente incompleto non
puo passare per una verifica completa.
"""
import argparse
from pathlib import Path
import sys
import unittest


def main(argv=None):
    parser = argparse.ArgumentParser(description="Test del pacchetto pilota.")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--pattern", default="test_*.py")
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parent
    loader = unittest.TestLoader()
    suite = loader.discover(str(root), pattern=args.pattern,
                            top_level_dir=str(root))
    runner = unittest.TextTestRunner(verbosity=2 if args.verbose else 1)
    result = runner.run(suite)
    total = result.testsRun
    skipped = [reason for _test, reason in result.skipped]
    print("")
    print("Test eseguiti: " + str(total) + "; falliti: " + str(len(result.failures)) +
          "; errori: " + str(len(result.errors)) + "; saltati: " +
          str(len(skipped)))
    for label, entries in (("FALLIMENTI", result.failures), ("ERRORI", result.errors)):
        if not entries:
            continue
        print("")
        print(label + ":")
        for test, text in entries:
            print("--- " + str(test))
            for line in str(text).rstrip().splitlines()[-12:]:
                print("    " + line)
    if skipped:
        print("Motivi degli skip (verifiche HPC-only):")
        for reason in sorted(set(skipped)):
            print("  - " + str(reason))
    code = 0 if result.wasSuccessful() else 1
    print("Codice di uscita dell'esecutore dei test: " + str(code))
    return code


if __name__ == "__main__":
    sys.exit(main())
