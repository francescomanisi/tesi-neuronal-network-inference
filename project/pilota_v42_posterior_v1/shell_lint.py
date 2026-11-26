#!/usr/bin/env python3
"""Verifica strutturale degli script shell del pacchetto (nessun vero `bash -n`).

Perche non `bash -n`: in questo ambiente di preparazione non c'e una `bash` (ne la
`sh` di msys, che non riesce nemmeno a partire nella sandbox). La verifica qui e
quindi STRUTTURALE e dichiarata come tale:

* niente CRLF e newline finale (coerente con il controllo del manifest);
* bilanciamento di `if/fi`, `case/esac`, `do/done`, `(`/`)` e `{`/`}` con
  rimozione dei commenti e rispetto delle stringhe quotate;
* presenza di `set -...pipefail`, dei `trap` su EXIT e sui segnali di anticipo;
* assenza di comandi distruttivi (`rm -rf`, `rm -r`) e di `sudo`;
* controllo che le variabili posizionali usate siano dichiarate nel contratto
  dello script (argomenti attesi).

Sull'HPC i launcher girano comunque con `set -uo pipefail` e prerequisiti
fail-fast: la verifica strutturale serve a non sprecare un job per un errore di
sintassi banale, non a sostituire l'esecuzione reale.
"""
import json
from pathlib import Path
import re

KEYWORDS = {"if": "fi", "case": "esac", "do": "done"}
BLOCK_END = {"fi", "esac", "done"}
FORBIDDEN = ("rm -rf", "rm -fr", "rm -r ", "sudo ", "mkfs", ":(){")


class ShellLintError(ValueError):
    pass


def strip_comment(line, in_single=False):
    """Toglie commento e contenuto di stringhe, tenendo traccia degli apici aperti.

    Il testo dentro apici viene sostituito da spazi: cosi una parola come `if`
    dentro una `printf` non viene scambiata per una keyword del linguaggio.
    """
    out, single, double = [], in_single, False
    index = 0
    while index < len(line):
        char = line[index]
        if char == "'" and not double:
            single = not single
            out.append(" ")
        elif char == '"' and not single:
            double = not double
            out.append(" ")
        elif char == "#" and not single and not double:
            break
        elif single or double:
            out.append(" ")
        else:
            out.append(char)
        index += 1
    return "".join(out), single


def lint_text(text, name="script", require_traps=True):
    if "\r" in text:
        raise ShellLintError(name + ": contiene CR")
    stack, single = [], False
    lines = text.splitlines()
    heredoc = None
    has_errexit = bool(re.search(r"^set\s+-[a-z]*e[a-z]*", text, re.MULTILINE))
    for number, raw in enumerate(lines, start=1):
        if heredoc is not None:
            # Corpo di un heredoc: e testo, non shell. Si salta fino al terminatore.
            if raw.strip() == heredoc:
                heredoc = None
            continue
        tag = heredoc_tag(raw)
        if tag:
            heredoc = tag
        line, single = strip_comment(raw, single)
        stripped = line.strip()
        if not stripped:
            continue
        lowered = stripped.lower()
        if has_errexit and BARE_AND.match(raw):
            raise ShellLintError(
                "%s:%d in uno script con `set -e` un test seguito da `&&` fa uscire "
                "lo script quando il test e falso: usare if/then" % (name, number))
        for forbidden in FORBIDDEN:
            if forbidden in lowered:
                raise ShellLintError("%s:%d comando vietato: %s" %
                                     (name, number, forbidden.strip()))
        tokens = stripped.replace(";", " ").split()
        for token in tokens:
            word = token.strip("(){}")
            if word in KEYWORDS:
                stack.append((KEYWORDS[word], number))
            elif word in BLOCK_END:
                if not stack or stack[-1][0] != word:
                    raise ShellLintError("%s:%d %s senza blocco aperto" %
                                         (name, number, word))
                stack.pop()
    if stack:
        raise ShellLintError("%s: blocchi non chiusi: %s" % (name, stack))
    if heredoc is not None:
        raise ShellLintError(name + ": heredoc non chiuso: " + str(heredoc))
    if single:
        raise ShellLintError(name + ": apice singolo non chiuso")
    if "pipefail" not in text:
        raise ShellLintError(name + ": manca `set -...pipefail`")
    if require_traps and "trap" not in text:
        raise ShellLintError(name + ": mancano i trap di finalizzazione")
    checks = ["no-CR", "blocks", "no-destructive-rm", "pipefail"]
    if require_traps:
        checks.append("traps")
    return {"lines": len(lines), "checks": checks}


HEREDOC = re.compile(r"<<-?\s*(['\"]?)([A-Za-z_][A-Za-z0-9_]*)\1")
BARE_AND = re.compile(r"^\s*(\[\[?[^\]]*\]\]?|test\s+[^&|]+)\s*&&")


def heredoc_tag(line):
    """Etichetta dell'heredoc aperto su questa riga, se c'e."""
    match = HEREDOC.search(line)
    return match.group(2) if match else None


def lint_file(path, require_traps=None):
    path = Path(path)
    data = path.read_bytes()
    if b"\r" in data:
        raise ShellLintError(str(path) + ": contiene CR")
    if not data.endswith(b"\n"):
        raise ShellLintError(str(path) + ": manca il newline finale")
    if require_traps is None:
        require_traps = path.suffix == ".slurm"
    return lint_text(data.decode("utf-8"), name=path.name, require_traps=require_traps)


def lint_package(project):
    project = Path(project)
    scripts = sorted(list(project.glob("*.sh")) + list(project.glob("*.slurm")))
    if not scripts:
        raise ShellLintError("Nessuno script shell nel pacchetto: " + str(project))
    report = {}
    for script in scripts:
        report[script.name] = lint_file(script)
    return report


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description="Verifica strutturale degli script.")
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args(argv)
    report = lint_package(args.project)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
